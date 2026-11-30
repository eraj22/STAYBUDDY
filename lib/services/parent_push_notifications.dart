import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart' show defaultTargetPlatform, TargetPlatform;
import 'package:firebase_messaging/firebase_messaging.dart';
import 'package:flutter_local_notifications/flutter_local_notifications.dart';

import '../api.dart';
import 'parent_notification_audio_stub.dart'
    if (dart.library.html) 'parent_notification_audio_web.dart'
    as notification_audio;

class ParentPushNotifications {
  ParentPushNotifications._();

  static final ParentPushNotifications instance = ParentPushNotifications._();
  final FirebaseMessaging _messaging = FirebaseMessaging.instance;
  final FlutterLocalNotificationsPlugin _local = FlutterLocalNotificationsPlugin();
  bool _initialized = false;
  static const String _webVapidKey = String.fromEnvironment(
    'FIREBASE_WEB_VAPID_KEY',
  );

  static const AndroidNotificationChannel _normalChannel = AndroidNotificationChannel(
    'staybuddy_general_sound_v2',
    'StayBuddy notifications',
    description: 'Attendance, rent, and hostel updates',
    importance: Importance.high,
    playSound: true,
    sound: RawResourceAndroidNotificationSound('normal_notification'),
  );
  static const AndroidNotificationChannel _emergencyChannel = AndroidNotificationChannel(
    'staybuddy_emergency_sound_v2',
    'Emergency alerts',
    description: 'Urgent safety alerts for your child',
    importance: Importance.max,
    playSound: true,
    sound: RawResourceAndroidNotificationSound('emergency_alert'),
  );

  Future<void> initialize() async {
    if (_initialized) return;
    if (kIsWeb) notification_audio.prepareNotificationAudio();
    final permission = await _messaging.requestPermission(alert: true, badge: true, sound: true);
    if (permission.authorizationStatus == AuthorizationStatus.denied) return;
    await _local.initialize(
      settings: const InitializationSettings(
        android: AndroidInitializationSettings('@mipmap/ic_launcher'),
        iOS: DarwinInitializationSettings(),
        web: WebInitializationSettings(),
      ),
    );
    if (!kIsWeb) {
      final android = _local.resolvePlatformSpecificImplementation<AndroidFlutterLocalNotificationsPlugin>();
      await android?.createNotificationChannel(_normalChannel);
      await android?.createNotificationChannel(_emergencyChannel);
      await _messaging.setForegroundNotificationPresentationOptions(alert: false, badge: true, sound: false);
    }
    FirebaseMessaging.onMessage.listen(_showForegroundNotification);
    _messaging.onTokenRefresh.listen(_registerToken);
    if (kIsWeb) {
      if (_webVapidKey.isEmpty) {
        debugPrint('Web push is not registered: provide FIREBASE_WEB_VAPID_KEY at build time.');
        _initialized = true;
        return;
      }
      await _registerToken(await _messaging.getToken(
        vapidKey: _webVapidKey,
        serviceWorkerScriptPath: 'firebase-messaging-sw.js',
      ));
    } else {
      await _registerToken(await _messaging.getToken());
    }
    _initialized = true;
  }

  Future<void> _registerToken(String? token) async {
    if (token == null || token.isEmpty) return;
    try {
      final platform = kIsWeb ? 'web' : defaultTargetPlatform == TargetPlatform.android ? 'android' : defaultTargetPlatform == TargetPlatform.iOS ? 'ios' : 'unknown';
      await Api().registerNotificationDevice(token, platform);
    } catch (_) {
      // Token refresh will retry registration when connectivity returns.
    }
  }

  Future<void> _showForegroundNotification(RemoteMessage message) async {
    final emergency = (message.data['type'] ?? '').toString().toLowerCase().contains('emergency');
    if (kIsWeb) notification_audio.playNotificationSound(emergency: emergency);
    final androidDetails = AndroidNotificationDetails(
      emergency ? _emergencyChannel.id : _normalChannel.id,
      emergency ? _emergencyChannel.name : _normalChannel.name,
      channelDescription: emergency ? _emergencyChannel.description : _normalChannel.description,
      importance: emergency ? Importance.max : Importance.high,
      priority: emergency ? Priority.max : Priority.high,
      playSound: true,
      sound: RawResourceAndroidNotificationSound(emergency ? 'emergency_alert' : 'normal_notification'),
    );
    final details = NotificationDetails(
      android: androidDetails,
      web: WebNotificationDetails(
        isSilent: false,
        requireInteraction: emergency,
        renotify: true,
      ),
      iOS: DarwinNotificationDetails(
        presentAlert: true,
        presentBadge: true,
        presentSound: true,
        sound: emergency ? 'emergency_alert.wav' : 'normal_notification.wav',
      ),
    );
    await _local.show(
      id: message.messageId.hashCode,
      title: message.notification?.title ?? (emergency ? 'Emergency alert' : 'StayBuddy notification'),
      body: message.notification?.body ?? '',
      notificationDetails: details,
    );
  }
}
