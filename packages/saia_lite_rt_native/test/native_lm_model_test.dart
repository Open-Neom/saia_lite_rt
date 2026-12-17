import 'dart:async';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:litertlm_dart/litertlm_dart.dart' as lm;
import 'package:saia_lite_rt/saia_lite_rt.dart';
import 'package:saia_lite_rt_native/saia_lite_rt_native.dart';
import 'package:saia_lite_rt_native/src/native_lm_model.dart';

void main() {
  test('loader accepts only local LiteRT-LM files', () async {
    const NativeLiteRtLmLoader load = loadNativeLiteRtLm;
    for (final path in [
      'https://example.com/model.litertlm',
      '//server/share/model.litertlm',
      'file:///tmp/model.litertlm',
      'relative.litertlm',
      '/tmp/model.task',
    ]) {
      await expectLater(load(path, accelerator: 'cpu'), throwsArgumentError);
    }
  });

  test('rejects a renamed file before creating a native engine', () async {
    if (!await supportsNativeLiteRtLm()) return;
    final dir = await Directory.systemTemp.createTemp('saia_native_test_');
    addTearDown(() => dir.delete(recursive: true));
    final file = await File('${dir.path}/bad.litertlm').writeAsString('GGUF');
    await expectLater(
      loadNativeLiteRtLm(file.path, accelerator: 'cpu'),
      throwsA(isA<lm.LiteRtLmBundleException>()),
    );
  });

  test('isolates prompts and applies the per-reply token limit', () async {
    final configs = <lm.ConversationConfig>[];
    final prompts = <String>[];
    var closed = 0;
    final model = NativeLmModel(
      open: (config) async {
        configs.add(config);
        return (
          send: (message) {
            expect(message.role, lm.Role.user);
            prompts.add(message.text);
            return Stream.fromIterable([
              lm.Message.model('a'),
              lm.Message(role: lm.Role.model, channels: {'thought': 'hidden'}),
              lm.Message.model('b'),
            ]);
          },
          close: () async {
            closed++;
          },
        );
      },
      closeEngine: () async {},
    );
    addTearDown(model.dispose);
    expect(model.backend, 'CPU');
    expect(
      await model
          .generateStream('one', maxTokens: 64, temp: 0, topK: 1)
          .toList(),
      ['a', 'b'],
    );
    await model.generateStream('two', maxTokens: 4, temperature: 0.1).drain();
    expect(prompts, ['one', 'two']);
    expect(configs.map((c) => c.maxOutputTokens), [64, 4]);
    expect(configs.map((c) => c.samplerConfig!.temperature), [0, 0.1]);
    expect(configs.first.samplerConfig!.topK, 1);
    expect(configs.every((c) => c.initialMessages.isEmpty), isTrue);
    expect(closed, 2);
  });

  test(
    'cancel before first token waits for native work and closes the turn',
    () async {
      final started = Completer<void>();
      final stopped = Completer<void>();
      final events = <String>[];
      final chunks = StreamController<lm.Message>(
        onListen: started.complete,
        onCancel: () async {
          events.add('cancel');
          await stopped.future;
          events.add('drained');
        },
      );
      final model = NativeLmModel(
        open: (_) async => (
          send: (_) => chunks.stream,
          close: () async => events.add('closed'),
        ),
        closeEngine: () async => events.add('disposed'),
      );
      final sub = model
          .generateStream('prompt')
          .listen((_) => fail('no reply'));
      await started.future;
      final cancel = sub.cancel();
      await Future<void>.delayed(Duration.zero);
      expect(events, ['cancel']);
      stopped.complete();
      await cancel;
      await chunks.close();
      await Future.wait([model.dispose(), model.dispose()]);
      expect(events, ['cancel', 'drained', 'closed', 'disposed']);
      await expectLater(
        model.generateStream('again'),
        emitsError(isStateError),
      );
    },
  );

  test('disposal during conversation creation prevents sending', () async {
    final started = Completer<void>();
    final pending = Completer<NativeConversation>();
    var closed = false;
    final model = NativeLmModel(
      open: (_) {
        started.complete();
        return pending.future;
      },
      closeEngine: () async {},
    );
    final result = expectLater(
      model.generateStream('one'),
      emitsError(isStateError),
    );
    await started.future;
    final disposal = model.dispose();
    pending.complete((
      send: (_) => fail('must not send after disposal'),
      close: () async {
        closed = true;
      },
    ));
    await Future.wait([result, disposal]);
    expect(closed, isTrue);
  });

  group('JSON generation', () {
    const schema = <String, dynamic>{
      'type': 'object',
      'properties': {
        'ok': {'type': 'boolean'},
      },
      'required': ['ok'],
    };
    const unsupported = lm.ConstraintUnsupportedException('unsupported');
    Stream<String> generate(LiteRtStructuredLmModel model) =>
        model.generateJsonStream('test', jsonSchema: schema, maxTokens: 23);

    test('uses a JSON schema and greedy decoding', () async {
      final model = NativeLmModel(
        open: (config) async {
          expect(
            (config.responseFormat as lm.JsonResponseFormat).schema,
            schema,
          );
          expect(config.maxOutputTokens, 23);
          expect(config.samplerConfig!.temperature, 0);
          expect(config.samplerConfig!.topK, 1);
          return (
            send: (_) => Stream.value(lm.Message.model('{"ok":true}')),
            close: () async {},
          );
        },
        closeEngine: () async {},
      );
      addTearDown(model.dispose);
      expect(await generate(model).join(), '{"ok":true}');
    });

    for (final rejectOnOpen in [true, false]) {
      test(
        'retries once after refusal at ${rejectOnOpen ? "open" : "send"}',
        () async {
          final events = <String>[];
          final model = NativeLmModel(
            open: (config) async {
              expect(config.maxOutputTokens, 23);
              expect(config.samplerConfig!.temperature, 0);
              expect(config.samplerConfig!.topK, 1);
              final constrained = config.responseFormat != null;
              events.add(constrained ? 'json' : 'text');
              if (constrained && rejectOnOpen) throw unsupported;
              return (
                send: (message) {
                  expect(message.text, 'test');
                  return constrained
                      ? Stream<lm.Message>.error(unsupported)
                      : Stream.value(lm.Message.model('fallback'));
                },
                close: () async {
                  await Future<void>.delayed(Duration.zero);
                  events.add('closed');
                },
              );
            },
            closeEngine: () async {},
          );
          addTearDown(model.dispose);
          expect(await generate(model).join(), 'fallback');
          expect(events, [
            'json',
            if (!rejectOnOpen) 'closed',
            'text',
            'closed',
          ]);
        },
      );
    }

    test('propagates a refusal after the first text without retry', () async {
      Stream<lm.Message> partial(lm.Message _) async* {
        yield lm.Message.model('{');
        throw unsupported;
      }

      var closed = 0;
      final model = NativeLmModel(
        open: (_) async => (
          send: partial,
          close: () async {
            closed++;
          },
        ),
        closeEngine: () async {},
      );
      addTearDown(model.dispose);
      await expectLater(
        generate(model),
        emitsInOrder(['{', emitsError(same(unsupported)), emitsDone]),
      );
      expect(closed, 1);
    });

    test('propagates non-schema errors without retry', () async {
      var attempts = 0;
      final model = NativeLmModel(
        open: (_) async {
          attempts++;
          throw StateError('closed');
        },
        closeEngine: () async {},
      );
      addTearDown(model.dispose);
      await expectLater(generate(model), emitsError(isStateError));
      expect(attempts, 1);
    });

    for (final fallback in [true, false]) {
      test(
        'cancels the ${fallback ? "fallback" : "JSON"} turn before its first token',
        () async {
          final started = Completer<void>();
          final events = <String>[];
          final pending = StreamController<lm.Message>(
            onListen: started.complete,
            onCancel: () => events.add('cancelled'),
          );
          final model = NativeLmModel(
            open: (config) async {
              if (fallback && config.responseFormat != null) throw unsupported;
              return (
                send: (_) => pending.stream,
                close: () async => events.add('closed'),
              );
            },
            closeEngine: () async {},
          );
          addTearDown(model.dispose);
          final sub = generate(model).listen((_) => fail('unexpected output'));
          await started.future;
          await sub.cancel();
          await pending.close();
          expect(events, ['cancelled', 'closed']);
        },
      );
    }
  });

  // Optional real inference, using a local file supplied by the tester.
  final modelPath = Platform.environment['SAIA_LITERTLM_MODEL'];
  test(
    'local CPU inference',
    () async {
      final model = await loadNativeLiteRtLm(modelPath!, accelerator: 'cpu');
      addTearDown(model.dispose);
      final reply = await model
          .generateStream('What is 2 + 2?', maxTokens: 16, topK: 1, temp: 0)
          .join();
      expect(reply.trim(), isNotEmpty);
    },
    skip: modelPath == null,
    timeout: const Timeout(Duration(minutes: 2)),
  );
}
