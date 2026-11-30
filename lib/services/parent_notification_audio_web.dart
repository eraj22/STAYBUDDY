import 'dart:html' as html;

final html.AudioElement _normalAlert = html.AudioElement()
  ..src = 'sounds/normal_notification.wav'
  ..preload = 'auto';
final html.AudioElement _emergencyAlert = html.AudioElement()
  ..src = 'sounds/emergency_alert.wav'
  ..preload = 'auto';
bool _audioUnlocked = false;
bool _unlockListenerAdded = false;

void prepareNotificationAudio() {
  if (_unlockListenerAdded) return;
  _unlockListenerAdded = true;
  html.document.addEventListener('pointerdown', _unlockAudio, true);
  html.document.addEventListener('keydown', _unlockAudio, true);
}

void _unlockAudio(html.Event _) {
  if (_audioUnlocked) return;
  _audioUnlocked = true;
  html.document.removeEventListener('pointerdown', _unlockAudio, true);
  html.document.removeEventListener('keydown', _unlockAudio, true);
  for (final audio in [_normalAlert, _emergencyAlert]) {
    audio.volume = 0;
    audio.play().then((_) {
      audio.pause();
      audio.currentTime = 0;
      audio.volume = 1;
    }).catchError((_) {
      _audioUnlocked = false;
    });
  }
}

DateTime _lastPlayed = DateTime.fromMillisecondsSinceEpoch(0);

void playNotificationSound({required bool emergency}) {
  // Avoid a double sound when a push message and the in-app check arrive together.
  final now = DateTime.now();
  if (now.difference(_lastPlayed) < const Duration(seconds: 3)) return;
  _lastPlayed = now;
  final audio = emergency ? _emergencyAlert : _normalAlert;
  audio.currentTime = 0;
  audio.volume = 1;
  audio.play().catchError((_) {});
}
