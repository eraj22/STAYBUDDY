import 'package:just_audio/just_audio.dart';

// Android / iOS: plays the bundled sounds with just_audio while the app is open.
// (When the app is closed, push notifications use the same sounds through the
// Android res/raw and iOS Runner copies.)

AudioPlayer? _player;
DateTime _lastPlayed = DateTime.fromMillisecondsSinceEpoch(0);

void prepareNotificationAudio() {}

void playNotificationSound({required bool emergency}) {
  // Avoid a double sound when a push message and the in-app check arrive together.
  final now = DateTime.now();
  if (now.difference(_lastPlayed) < const Duration(seconds: 3)) return;
  _lastPlayed = now;
  () async {
    try {
      final player = _player ??= AudioPlayer();
      await player.setAsset(emergency ? 'assets/sounds/emergency_alert.wav' : 'assets/sounds/normal_notification.wav');
      await player.setVolume(1);
      await player.play();
    } catch (_) {
      // Audio is a convenience: never let it break the app.
    }
  }();
}
