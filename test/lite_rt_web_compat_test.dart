import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter_test/flutter_test.dart';
import 'package:saia_lite_rt/saia_lite_rt.dart';

void main() {
  test('native Gemma import has its own identity outside browser defaults', () {
    final gemma = LiteRtModelCatalog.findById('gemma3-270m-it-q8')!;
    expect(gemma.name, 'Gemma 3 270M');
    expect(gemma.downloadUrl, endsWith('/gemma3-270m-it-q8.litertlm'));
    expect(gemma.sha256Hex, matches(RegExp(r'^[a-f0-9]{64}$')));
    expect(gemma.requiresHfToken, isTrue);
    expect(LiteRtModelCatalog.webCompatible, isNot(contains(gemma)));
    final webAlias = LiteRtModelCatalog.findById('gemma3-270m-web')!;
    expect(webAlias.id, 'qwen3-06b');
    expect(webAlias.name, 'Itzli Fugaz · 0.6B');
  });

  test('native initialization requires an explicitly registered loader', () async {
    final service = SaiaLiteRt.instance;
    await expectLater(service.loadLiteRtLm(), throwsUnsupportedError);
    SaiaLiteRt.registerNativeLmLoader((path, {required accelerator, onProgress}) async {
      throw StateError('Initialization should not load any weights');
    });
    addTearDown(() => SaiaLiteRt.registerNativeLmLoader(null));
    await service.loadLiteRtLm();
    expect(service.isLmModelLoaded('gemma3-270m-it-q8.litertlm'), isFalse);
    await expectLater(
      service.loadLiteRtLm(moduleUrl: 'http://example.com/model.js'),
      throwsArgumentError,
    );
  }, skip: kIsWeb);

  test('LiteRtModelCatalog.webCompatible excludes native .gguf and .cact artifacts', () {
    final webModels = LiteRtModelCatalog.webCompatible;
    expect(webModels, isNotEmpty);

    for (final model in webModels) {
      final lower = model.downloadUrl.toLowerCase();
      expect(lower.endsWith('.gguf'), isFalse, reason: model.id);
      expect(lower.endsWith('.cact'), isFalse, reason: model.id);
      expect(model.isWebCompatible, isTrue, reason: model.id);
    }

    final excludedIds = LiteRtModelCatalog.catalogEntries
        .where((m) => !m.isWebCompatible)
        .map((m) => m.id)
        .toSet();
    expect(excludedIds, containsAll(['kitten-tts-2-emb4', 'needle-3-mobile', 'whistle-stt-int4']));
  });

  test('LiteRtUrlPolicy core loader exposes window.LiteRtTensor', () {
    final script = LiteRtUrlPolicy.buildCoreModuleLoaderScript(
      'https://cdn.jsdelivr.net/npm/@litertjs/core/+esm',
    );
    expect(script, contains('window.LiteRtTensor = mod.Tensor'));
  });

  test('Cache API contract validates URLs and exposes stable bucket name', () async {
    expect(LiteRtUrlPolicy.defaultWebModelCacheName, 'saia-litert-models-v1');
    final svc = SaiaLiteRt.instance;
    expect(
      await svc.isModelCached(
        'https://huggingface.co/litert-community/gemma-3-1b-it/resolve/main/model.task',
      ),
      isFalse,
    );
    expect(
      await svc.deleteCachedModel(
        'https://huggingface.co/litert-community/gemma-3-1b-it/resolve/main/model.task',
      ),
      isFalse,
    );
    expect(await svc.clearModelCache(), isFalse);
    await expectLater(
      () => svc.isModelCached('http://169.254.169.254/latest/meta-data'),
      throwsArgumentError,
    );
  });

  test('Gemma 4 E2B and E4B .litertlm bundles are web-compatible, ungated, and sovereignly branded', () {
    final e2b = LiteRtModelCatalog.findById('gemma4-e2b-web');
    final e4b = LiteRtModelCatalog.findById('gemma4-e4b-web');
    expect(e2b, isNotNull);
    expect(e4b, isNotNull);
    expect(e2b!.name, 'Itzli Centella · E2B');
    expect(e4b!.name, 'Itzli Semilla · E4B');
    expect(e2b.isWebCompatible, isTrue);
    expect(e4b.isWebCompatible, isTrue);
    expect(e2b.requiresHfToken, isFalse);
    expect(e4b.requiresHfToken, isFalse);
    expect(e2b.downloadUrl.endsWith('.litertlm'), isTrue);
    expect(e4b.downloadUrl.endsWith('.litertlm'), isTrue);
    expect(
      e2b.downloadUrl,
      contains('cccc664ea93091c52eeb7867ad4e5466357e14f3'),
    );
  });

  test('selectRecommendedWebPrimaryModel promotes Gemma 4 E4B/E2B when browser resources fit', () {
    final e4b = LiteRtModelCatalog.selectRecommendedWebPrimaryModel(
      availableStorageBytes: 6 * 1024 * 1024 * 1024,
      deviceMemoryGb: 16.0,
    );
    expect(e4b?.id, 'gemma4-e4b-web');

    final e2b = LiteRtModelCatalog.selectRecommendedWebPrimaryModel(
      availableStorageBytes: 4 * 1024 * 1024 * 1024,
      deviceMemoryGb: 8.0,
    );
    expect(e2b?.id, 'gemma4-e2b-web');

    final mid = LiteRtModelCatalog.selectRecommendedWebPrimaryModel(
      availableStorageBytes: 2 * 1024 * 1024 * 1024,
      deviceMemoryGb: 4.0,
    );
    expect(mid?.id, 'qwen3-17b');
  });
}
