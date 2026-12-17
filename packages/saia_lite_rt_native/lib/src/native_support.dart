import 'dart:ffi';

import 'package:device_info_plus/device_info_plus.dart';

/// Check the process ABI, not just the hardware. A 32-bit app cannot load
/// LiteRT-LM's arm64 native assets even on a 64-bit phone.
Future<bool> supportsNativeLiteRtLm() async {
  switch (Abi.current()) {
    case Abi.androidArm64:
      try {
        return (await DeviceInfoPlugin().androidInfo).version.sdkInt >= 30;
      } catch (_) {
        return false;
      }
    case Abi.iosArm64:
    case Abi.macosArm64:
    case Abi.linuxArm64:
    case Abi.linuxX64:
    case Abi.windowsX64:
      return true;
    default:
      return false;
  }
}
