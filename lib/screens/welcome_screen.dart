import 'dart:async';
import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import '../routes.dart';
import '../theme.dart';
import '../theme/responsive.dart';
import '../widgets/video_scaffold.dart';
import '../widgets/app_button.dart';
import '../widgets/responsive_shell.dart';

class WelcomeScreen extends StatefulWidget {
  const WelcomeScreen({super.key});

  @override
  State<WelcomeScreen> createState() => _WelcomeScreenState();
}

class _WelcomeScreenState extends State<WelcomeScreen>
    with SingleTickerProviderStateMixin {
  Timer? _timer;

  late final AnimationController _controller;
  late final Animation<double> _bgFade;
  late final Animation<double> _bgScale;

  @override
  void initState() {
    super.initState();

    _controller = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1000),
    );

    _bgFade = CurvedAnimation(parent: _controller, curve: Curves.easeOut);
    _bgScale = Tween<double>(
      begin: 1.04,
      end: 1.0,
    ).animate(CurvedAnimation(parent: _controller, curve: Curves.easeOutCubic));
    _controller.forward();

    _timer = Timer(const Duration(seconds: 10), () {
      if (!mounted) return;
      Navigator.pushReplacementNamed(context, Routes.role);
    });
  }

  @override
  void dispose() {
    _timer?.cancel();
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return VideoScaffold(
      child: FadeTransition(
        opacity: _bgFade,
        child: ScaleTransition(
          scale: _bgScale,
          child: SafeArea(
            child: ResponsiveShell.isWebPreview(context)
                ? _buildWebWelcome(context)
                : Column(
                    children: [
                // Top illustration area — flexes to fill whatever space
                // is left above the bottom card, on any screen height.
                Expanded(
                  child: Stack(
                    alignment: Alignment.center,
                    children: [
                      Positioned(
                        top: -40,
                        right: -40,
                        child: Container(
                          width: context.wp(180),
                          height: context.wp(180),
                          decoration: BoxDecoration(
                            shape: BoxShape.circle,
                            color: Colors.white.withOpacity(0.04),
                          ),
                        ),
                      ),
                      Positioned(
                        bottom: 30,
                        left: -30,
                        child: Container(
                          width: context.wp(120),
                          height: context.wp(120),
                          decoration: BoxDecoration(
                            shape: BoxShape.circle,
                            color: Colors.white.withOpacity(0.04),
                          ),
                        ),
                      ),
                      _buildCityIllustration(context),
                    ],
                  ),
                ),

                // Bottom card — height driven by content + safe padding,
                // never a hardcoded pixel value, so it never overflows
                // on short devices (iPhone SE, small Android phones).
                _buildBottomCard(context),
                    ],
                  ),
          ),
        ),
      ),
    );
  }

  Widget _buildWebWelcome(BuildContext context) {
    return Center(
      child: SingleChildScrollView(
        padding: const EdgeInsets.symmetric(horizontal: 32, vertical: 28),
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 1120),
          child: LayoutBuilder(
            builder: (context, constraints) {
              final compact = constraints.maxWidth < 820;
              final copy = _buildWebWelcomeCopy(context);
              final illustration = _buildWebWelcomeIllustration(context);

              if (compact) {
                return Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [illustration, const SizedBox(height: 28), copy],
                );
              }

              return Row(
                crossAxisAlignment: CrossAxisAlignment.center,
                children: [
                  Expanded(flex: 11, child: copy),
                  const SizedBox(width: 48),
                  Expanded(flex: 9, child: illustration),
                ],
              );
            },
          ),
        ),
      ),
    );
  }

  Widget _buildWebWelcomeCopy(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 13, vertical: 7),
          decoration: BoxDecoration(
            color: Colors.white.withOpacity(.12),
            borderRadius: BorderRadius.circular(20),
            border: Border.all(color: Colors.white.withOpacity(.2)),
          ),
          child: Text(
            'RESIDENT HOUSING',
            style: GoogleFonts.dmSans(
              color: Colors.white.withOpacity(.86),
              fontSize: 11,
              fontWeight: FontWeight.w700,
              letterSpacing: 1.2,
            ),
          ),
        ),
        const SizedBox(height: 22),
        Text(
          'Find your\nperfect stay',
          style: GoogleFonts.playfairDisplay(
            fontSize: 54,
            height: 1.04,
            fontWeight: FontWeight.w700,
            color: Colors.white,
          ),
        ),
        const SizedBox(height: 16),
        ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 480),
          child: Text(
            'Discover hostels near your university with real-time availability and AI-powered recommendations.',
            style: GoogleFonts.dmSans(
              fontSize: 16,
              height: 1.55,
              color: Colors.white.withOpacity(.78),
            ),
          ),
        ),
        const SizedBox(height: 22),
        const Wrap(
          spacing: 9,
          runSpacing: 9,
          children: [
            _FeaturePill(icon: Icons.bed_rounded, label: 'Live beds'),
            _FeaturePill(icon: Icons.location_on_rounded, label: 'Nearby'),
            _FeaturePill(icon: Icons.star_rounded, label: 'AI Picks'),
          ],
        ),
        const SizedBox(height: 28),
        SizedBox(
          width: 220,
          child: AppPrimaryButton(
            label: 'Get started',
            trailingIcon: Icons.arrow_forward_rounded,
            onPressed: () => Navigator.pushReplacementNamed(context, Routes.role),
          ),
        ),
      ],
    );
  }

  Widget _buildWebWelcomeIllustration(BuildContext context) {
    return Container(
      height: 380,
      decoration: BoxDecoration(
        color: const Color(0xFF003C3F).withOpacity(.54),
        borderRadius: BorderRadius.circular(30),
        border: Border.all(color: Colors.white.withOpacity(.18)),
        boxShadow: [
          BoxShadow(
            color: Colors.black.withOpacity(.14),
            blurRadius: 32,
            offset: const Offset(0, 18),
          ),
        ],
      ),
      child: Stack(
        alignment: Alignment.center,
        children: [
          Positioned(
            top: 28,
            right: 34,
            child: Container(
              width: 150,
              height: 150,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: AppTheme.tealMint.withOpacity(.12),
              ),
            ),
          ),
          Positioned(
            bottom: 24,
            left: 22,
            child: Container(
              width: 95,
              height: 95,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: AppTheme.tealMint.withOpacity(.09),
              ),
            ),
          ),
          Transform.scale(
            scale: .86,
            child: _buildCityIllustration(context),
          ),
        ],
      ),
    );
  }

  Widget _buildCityIllustration(BuildContext context) {
    final short = context.isShortScreen;
    final content = Padding(
      padding: EdgeInsets.symmetric(horizontal: context.wp(32)),
      child: Column(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          Container(
            padding: EdgeInsets.symmetric(
              horizontal: context.wp(12),
              vertical: context.hp(5),
            ),
            decoration: BoxDecoration(
              color: Colors.white.withOpacity(0.12),
              borderRadius: BorderRadius.circular(20),
              border: Border.all(color: Colors.white.withOpacity(0.2)),
            ),
            child: Text(
              'Resident Housing',
              style: GoogleFonts.dmSans(
                fontSize: context.sp(11),
                color: Colors.white.withOpacity(0.8),
                fontWeight: FontWeight.w500,
                letterSpacing: 1.0,
              ),
            ),
          ),
          SizedBox(height: short ? context.hp(16) : context.hp(28)),
          FittedBox(
            fit: BoxFit.scaleDown,
            child: Row(
              mainAxisAlignment: MainAxisAlignment.center,
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                _buildBuilding(
                  context,
                  width: 44,
                  height: 80,
                  opacity: 0.15,
                  windows: 3,
                ),
                SizedBox(width: context.wp(6)),
                _buildBuilding(
                  context,
                  width: 58,
                  height: 120,
                  opacity: 0.28,
                  windows: 5,
                ),
                SizedBox(width: context.wp(6)),
                _buildBuilding(
                  context,
                  width: 46,
                  height: 70,
                  opacity: 0.20,
                  windows: 2,
                  accent: true,
                ),
                SizedBox(width: context.wp(6)),
                _buildBuilding(
                  context,
                  width: 60,
                  height: 100,
                  opacity: 0.25,
                  windows: 4,
                ),
                SizedBox(width: context.wp(6)),
                _buildBuilding(
                  context,
                  width: 38,
                  height: 60,
                  opacity: 0.14,
                  windows: 2,
                ),
              ],
            ),
          ),
          Container(
            height: 2,
            decoration: BoxDecoration(
              color: Colors.white.withOpacity(0.2),
              borderRadius: BorderRadius.circular(1),
            ),
          ),
        ],
      ),
    );
    return Center(
      child: ConstrainedBox(
        constraints: BoxConstraints(
          maxWidth: ResponsiveShell.isWebPreview(context) ? 900 : double.infinity,
        ),
        child: content,
      ),
    );
  }

  Widget _buildBuilding(
    BuildContext context, {
    required double width,
    required double height,
    required double opacity,
    required int windows,
    bool accent = false,
  }) {
    return Container(
      width: context.wp(width),
      height: context.hp(height),
      decoration: BoxDecoration(
        color: accent
            ? Colors.white.withOpacity(opacity + 0.08)
            : Colors.white.withOpacity(opacity),
        borderRadius: const BorderRadius.vertical(top: Radius.circular(4)),
        border: accent
            ? Border.all(color: AppTheme.tealMint.withOpacity(0.4), width: 1.5)
            : null,
      ),
      child: Padding(
        padding: const EdgeInsets.all(5),
        child: Column(
          children: List.generate(
            windows,
            (i) => Padding(
              padding: const EdgeInsets.only(bottom: 4),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                children: [_buildWindow(accent), _buildWindow(accent)],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildWindow(bool accent) {
    return Container(
      width: 8,
      height: 10,
      decoration: BoxDecoration(
        color: accent
            ? AppTheme.tealMint.withOpacity(0.6)
            : Colors.white.withOpacity(0.4),
        borderRadius: BorderRadius.circular(2),
      ),
    );
  }

  Widget _buildBottomCard(BuildContext context) {
    final short = context.isShortScreen;
    final webPreview = ResponsiveShell.isWebPreview(context);
    return Center(
      child: ConstrainedBox(
        constraints: BoxConstraints(
          maxWidth: webPreview ? 640 : double.infinity,
        ),
        child: Container(
      width: double.infinity,
      constraints: BoxConstraints(
        maxHeight: MediaQuery.of(context).size.height * (webPreview ? 0.72 : 0.62),
      ),
      decoration: BoxDecoration(
        color: AppTheme.bg,
        borderRadius: BorderRadius.all(Radius.circular(webPreview ? 28 : 30)),
        border: webPreview
            ? Border.all(color: AppTheme.tealMint.withOpacity(.18))
            : null,
      ),
      child: SingleChildScrollView(
        padding: EdgeInsets.fromLTRB(
          context.wp(28),
          context.hp(28),
          context.wp(28),
          context.hp(36),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: [
            if (!webPreview)
              Center(
                child: Container(
                  width: 40,
                  height: 4,
                  margin: EdgeInsets.only(
                    bottom: short ? context.hp(14) : context.hp(22),
                  ),
                  decoration: BoxDecoration(
                    color: AppTheme.border,
                    borderRadius: BorderRadius.circular(2),
                  ),
                ),
              ),

            Text(
              'Find your\nperfect stay',
              style: GoogleFonts.playfairDisplay(
                fontSize: context.sp(short ? 24 : 28),
                fontWeight: FontWeight.w700,
                color: AppTheme.textPrimary,
                height: 1.15,
              ),
            ),
            SizedBox(height: context.hp(10)),
            Text(
              'Discover hostels near your university with real-time availability and AI-powered recommendations.',
              style: GoogleFonts.dmSans(
                fontSize: context.sp(13),
                color: AppTheme.textMuted,
                height: 1.5,
              ),
            ),
            SizedBox(height: short ? context.hp(16) : context.hp(28)),

            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: const [
                _FeaturePill(icon: Icons.bed_rounded, label: 'Live beds'),
                _FeaturePill(icon: Icons.location_on_rounded, label: 'Nearby'),
                _FeaturePill(icon: Icons.star_rounded, label: 'AI Picks'),
              ],
            ),
            SizedBox(height: short ? context.hp(16) : context.hp(28)),

            Center(
              child: SizedBox(
                width: webPreview ? 280 : double.infinity,
                child: AppPrimaryButton(
                  label: 'Get started',
                  trailingIcon: Icons.arrow_forward_rounded,
                  onPressed: () =>
                      Navigator.pushReplacementNamed(context, Routes.role),
                ),
              ),
            ),
          ],
        ),
      ),
        ),
      ),
    );
  }
}

class _FeaturePill extends StatelessWidget {
  final IconData icon;
  final String label;
  const _FeaturePill({required this.icon, required this.label});

  @override
  Widget build(BuildContext context) {
    // On web the pills sit on the dark teal hero, so they use light colours.
    final web = ResponsiveShell.isWebPreview(context);
    final ink = web ? AppTheme.tealMint : AppTheme.teal;
    return Container(
      padding: EdgeInsets.symmetric(horizontal: web ? 14 : 12, vertical: web ? 8 : 6),
      decoration: BoxDecoration(
        color: web ? Colors.white.withOpacity(0.10) : AppTheme.teal.withOpacity(0.08),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: web ? Colors.white.withOpacity(0.28) : AppTheme.teal.withOpacity(0.2)),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, size: web ? 16 : 14, color: ink),
          const SizedBox(width: 5),
          Text(
            label,
            style: GoogleFonts.dmSans(
              fontSize: web ? 13.5 : 12,
              fontWeight: web ? FontWeight.w600 : FontWeight.w500,
              color: web ? Colors.white : AppTheme.teal,
            ),
          ),
        ],
      ),
    );
  }
}
