# saia_lite_rt_native

Optional [LiteRT-LM](https://pub.dev/packages/litertlm_dart) CPU provider for
`saia_lite_rt`. Only apps that include this package bundle the native engine.
The build hook fetches its platform library during the build. The runtime
accepts an absolute path to a local `.litertlm` file and never downloads weights.

Register the loader once in the native app's bindings, then load a model on
request. Each call to `generateStream` uses a fresh conversation. Cancelling
the subscription stops inference. Unload through the service to clear its
cache as well as release the engine.

```dart
import 'package:saia_lite_rt/saia_lite_rt.dart';
import 'package:saia_lite_rt_native/saia_lite_rt_native.dart';

Future<String> answer(String path, String prompt) async {
  if (!await supportsNativeLiteRtLm()) {
    throw UnsupportedError('Native LiteRT-LM unavailable');
  }
  SaiaLiteRt.registerNativeLmLoader(loadNativeLiteRtLm);
  final service = SaiaLiteRt.instance;
  await service.loadLiteRtLm();
  final model = await service.loadLmModel(path, accelerator: 'cpu');
  try {
    return await model.generateStream(prompt, maxTokens: 128).join();
  } finally {
    await service.unloadLmModel(path);
  }
}
```

For a real inference test, set `SAIA_LITERTLM_MODEL` to an absolute path
before running `flutter test`. For example, the
[Gemma 3 270M IT](https://huggingface.co/litert-community/gemma-3-270m-it)
repository offers `gemma3-270m-it-q8.litertlm` after accepting its terms.
Without that environment variable the inference test is skipped.

On macOS, `flutter test` stages bare dylibs while the Flutter runtime looks
for framework names. For the optional smoke test on Apple silicon, set
`FLUTTER_ROOT` to the Flutter SDK and `SAIA_LITERTLM_MODEL` to the local bundle.
Run the following from this package. The temporary links use the same libraries
as the native asset hook. Packaged apps already use framework names.

```sh
(
  set -eu
  env -u SAIA_LITERTLM_MODEL flutter test
  frameworks="$(mktemp -d)"
  trap 'rm -rf "$frameworks"' EXIT
  for name in LiteRtLm StreamProxy; do
    mkdir "$frameworks/$name.framework"
    ln -s "$PWD/build/native_assets/macos/lib$name.dylib" "$frameworks/$name.framework/$name"
  done
  DYLD_FRAMEWORK_PATH="$frameworks" SAIA_LITERTLM_MODEL="$SAIA_LITERTLM_MODEL" \
    "$FLUTTER_ROOT/bin/cache/dart-sdk/bin/dart" \
    "$FLUTTER_ROOT/bin/cache/flutter_tools.snapshot" test --no-pub
)
```
