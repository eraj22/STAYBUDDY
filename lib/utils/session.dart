import 'package:flutter/material.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../api.dart';
import '../routes.dart';

/// Navigator that owns the app's named routes (see main.dart). Screens that
/// live inside nested navigators (e.g. the parent portal) use it to leave the
/// portal, because the root navigator does not know the named routes.
final GlobalKey<NavigatorState> appNavigatorKey = GlobalKey<NavigatorState>();

/// Messenger used for app-wide banners such as new-notification alerts.
final GlobalKey<ScaffoldMessengerState> appMessengerKey = GlobalKey<ScaffoldMessengerState>();

/// Ends the session on the server, clears the stored token/user and returns
/// to the role selection screen.
Future<void> signOut() async {
  try {
    await Api().logout();
  } catch (_) {}
  await AuthStore.clear();
  try {
    final prefs = await SharedPreferences.getInstance();
    await prefs.remove(parentSelectedChildKey);
  } catch (_) {}
  appNavigatorKey.currentState?.pushNamedAndRemoveUntil(Routes.role, (_) => false);
}
