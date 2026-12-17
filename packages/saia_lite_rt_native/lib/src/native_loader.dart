import 'dart:io';

import 'package:litertlm_dart/litertlm_dart.dart' as lm;
import 'package:saia_lite_rt/saia_lite_rt.dart';

import 'native_support.dart';
import 'native_lm_model.dart';

export 'native_support.dart';

/// Register with [SaiaLiteRt.registerNativeLmLoader] to opt into local
/// LiteRT-LM inference. This provider uses CPU even when the caller prefers
/// GPU, so a generic Gemma 3 270M bundle works without GPU-specific drivers.
Future<LiteRtLmModel> loadNativeLiteRtLm(
  String modelPath, {
  required String accelerator,
  void Function(String status, double progress)? onProgress,
}) async {
  LiteRtUrlPolicy.validateAccelerator(accelerator);
  if (!modelPath.toLowerCase().endsWith('.litertlm') ||
      !File(modelPath).isAbsolute ||
      modelPath.startsWith('//') ||
      modelPath.startsWith(r'\\')) {
    throw ArgumentError('Choose a local .litertlm file by absolute path.');
  }
  if (!await supportsNativeLiteRtLm()) {
    throw UnsupportedError('Native LiteRT-LM is unavailable on this device.');
  }

  onProgress?.call('loading', 0);
  // Engine.create can delegate unknown formats to native code. Only pass a
  // complete LiteRT-LM container to it, including for files from the picker.
  final bundle = await lm.readBundleInfo(modelPath);
  if (!bundle.isComplete) {
    throw const FormatException('The LiteRT-LM file is incomplete.');
  }
  final engine = await lm.Engine.create(
    lm.EngineConfig(
      modelPath: modelPath,
      backend: const lm.Backend.cpu(),
      maxNumTokens: 2048,
    ),
  );
  try {
    onProgress?.call('ready', 1);
    return NativeLmModel(
      open: (config) async {
        final conversation = await engine.createConversation(config);
        return (
          send: conversation.sendMessageStream,
          close: conversation.close,
        );
      },
      closeEngine: engine.close,
    );
  } catch (_) {
    await engine.close();
    rethrow;
  }
}
