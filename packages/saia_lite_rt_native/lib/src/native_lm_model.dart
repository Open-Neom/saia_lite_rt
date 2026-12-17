import 'dart:async';

import 'package:litertlm_dart/litertlm_dart.dart' as lm;
import 'package:saia_lite_rt/saia_lite_rt.dart';

typedef NativeConversation = ({
  Stream<lm.Message> Function(lm.Message) send,
  Future<void> Function() close,
});

/// Reuse only the engine. Each request has its own conversation and history.
final class NativeLmModel implements LiteRtLmModel, LiteRtStructuredLmModel {
  NativeLmModel({required this.open, required this.closeEngine});

  final Future<NativeConversation> Function(lm.ConversationConfig) open;
  final Future<void> Function() closeEngine;
  Future<void>? _closing;

  @override
  String get backend => 'CPU';

  @override
  Stream<String> generateStream(
    String prompt, {
    int maxTokens = 512,
    double temp = 0.4,
    double? temperature,
    double topP = 0.9,
    int topK = 40,
    int? seed,
  }) async* {
    yield* _generate(
      prompt,
      lm.ConversationConfig(
        maxOutputTokens: maxTokens,
        samplerConfig: lm.SamplerConfig(
          topK: topK,
          topP: topP,
          temperature: temperature ?? temp,
          seed: seed ?? 0,
        ),
      ),
    );
  }

  @override
  Stream<String> generateJsonStream(
    String prompt, {
    required Map<String, dynamic> jsonSchema,
    required int maxTokens,
  }) async* {
    final config = lm.ConversationConfig(
      maxOutputTokens: maxTokens,
      samplerConfig: lm.SamplerConfig(topK: 1, topP: 0.9, temperature: 0),
      responseFormat: lm.ResponseFormat.json(jsonSchema),
    );
    // Both conversation creation and the reply stream can reject the
    // constraint. Never append a second attempt to a partial answer.
    var emitted = false;
    var retry = false;
    yield* _generate(prompt, config).transform(
      StreamTransformer<String, String>.fromHandlers(
        handleData: (chunk, sink) {
          emitted = true;
          sink.add(chunk);
        },
        handleError: (error, stack, sink) {
          if (!emitted && error is lm.ConstraintUnsupportedException) {
            retry = true;
            sink.close();
          } else {
            sink.addError(error, stack);
          }
        },
      ),
    );
    if (retry) {
      yield* generateStream(prompt, maxTokens: maxTokens, temp: 0, topK: 1);
    }
  }

  Stream<String> _generate(String prompt, lm.ConversationConfig config) async* {
    _ensureOpen();
    final conversation = await open(config);
    try {
      _ensureOpen();
      // Forward cancellation directly to LiteRT-LM, including during prefill
      // before it emits the first token. Its subscription drains the native
      // turn before cancel completes.
      yield* conversation
          .send(lm.Message.user(prompt))
          .map((message) => message.text)
          .where((text) => text.isNotEmpty);
    } finally {
      await conversation.close();
    }
  }

  void _ensureOpen() {
    if (_closing != null) throw StateError('The LiteRT-LM model is closed.');
  }

  // Engine.close stops active turns and waits for pending conversation opens.
  @override
  Future<void> dispose() => _closing ??= closeEngine();
}
