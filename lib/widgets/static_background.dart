import 'package:flutter/material.dart';

/// The app's background: one still image (a frame of the former background
/// video) used on every screen instead of a looping video. Faster to load,
/// lighter on battery, and identical everywhere.
class AppStaticBackground extends StatelessWidget {
  const AppStaticBackground({super.key});

  static const asset = 'assets/images/app_background.jpg';

  @override
  Widget build(BuildContext context) {
    return Image.asset(
      asset,
      fit: BoxFit.cover,
      width: double.infinity,
      height: double.infinity,
      gaplessPlayback: true,
      errorBuilder: (_, __, ___) => const DecoratedBox(
        decoration: BoxDecoration(
          gradient: LinearGradient(
            begin: Alignment.topLeft,
            end: Alignment.bottomRight,
            colors: [Color(0xFF0A3D3F), Color(0xFF063E40), Color(0xFF022426)],
          ),
        ),
      ),
    );
  }
}
