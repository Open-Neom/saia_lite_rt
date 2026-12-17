// Keep dart:ffi and the native libraries out of browser builds. Those use
// saia_lite_rt's existing web service instead.
export 'src/native_loader_stub.dart'
    if (dart.library.io) 'src/native_loader.dart';
