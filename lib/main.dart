import 'package:flutter/material.dart';
import 'package:firebase_core/firebase_core.dart';
import 'theme.dart';
import 'routes.dart';
import 'firebase_options.dart';
import 'models/owner_registration_draft.dart';

import 'screens/splash_screen.dart';
import 'screens/welcome_screen.dart';
import 'screens/role_screen.dart';
import 'screens/login_screen.dart';
import 'screens/signup_screen.dart';
import 'screens/hostels_screen.dart';
import 'screens/discover_hostel_home_page.dart';
import 'screens/location_access_screen.dart';
import 'screens/owner_login_screen.dart';
import 'screens/owner_info_screen.dart';
import 'screens/ai_recommendation_screen.dart';
import 'widgets/responsive_shell.dart';
import 'utils/session.dart';
import 'services/notification_alerts.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await OwnerRegistrationDraft.initialize();

  await Firebase.initializeApp(
    options: DefaultFirebaseOptions.currentPlatform,
  );

  runApp(const StayBuddyStudentApp());
  // Chime for normal alerts, siren for emergencies, for every signed-in role.
  NotificationAlerts.instance.start();
}

class StayBuddyStudentApp extends StatelessWidget {
  const StayBuddyStudentApp({super.key});

  @override
  Widget build(BuildContext context) {
    final appRoutes = <String, WidgetBuilder>{
      Routes.splash: (_) => const SplashScreen(),
      Routes.welcome: (_) => const WelcomeScreen(),
      Routes.role: (_) => const RoleScreen(),
      Routes.login: (_) => const LoginScreen(),
      Routes.signup: (_) => const SignupScreen(),
      Routes.hostels: (_) => const HostelsScreen(),
      Routes.discoverHostelHome: (_) => const DiscoverHostelHomePage(),
      Routes.locationAccess: (_) => const LocationAccessScreen(),
      Routes.aiRecommendation: (_) => const AiRecommendationScreen(),
      Routes.ownerLogin: (_) => const OwnerLoginScreen(),
      Routes.ownerInfo: (_) => const OwnerInfoScreen(),
    };

    return MaterialApp(
      title: "StayBuddy",
      debugShowCheckedModeBanner: false,
      theme: AppTheme.light(),
      // The app Navigator and ScaffoldMessenger live inside the phone frame.
      // Their overlays (dialogs, sheets, menus and SnackBars) therefore can
      // never expand to the surrounding desktop browser canvas.
      home: ResponsiveShell(
        child: ScaffoldMessenger(
          key: appMessengerKey,
          child: Navigator(
            key: appNavigatorKey,
            initialRoute: Routes.splash,
            onGenerateRoute: (settings) {
              final routeBuilder = appRoutes[settings.name];
              if (routeBuilder == null) return null;
              return MaterialPageRoute<void>(
                settings: settings,
                builder: routeBuilder,
              );
            },
          ),
        ),
      ),
    );
  }
}
