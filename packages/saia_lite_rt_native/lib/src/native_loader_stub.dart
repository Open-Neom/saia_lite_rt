import 'package:saia_lite_rt/saia_lite_rt.dart';

Future<bool> supportsNativeLiteRtLm() async => false;

Future<LiteRtLmModel> loadNativeLiteRtLm(
  String modelPath, {
  required String accelerator,
  void Function(String status, double progress)? onProgress,
}) async =>
    throw UnsupportedError('Local LiteRT-LM files require a native app.');
