import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import '../widgets/responsive_shell.dart';
import '../widgets/video_background.dart';
import '../widgets/three_d_container.dart';
import '../routes.dart';
import '../widgets/web_centered.dart';

class DiscoverHostelHomePage extends StatelessWidget {
  const DiscoverHostelHomePage({super.key});

  @override
  Widget build(BuildContext context) {
    const teal = Color(0xFF0B7C80);

    return ResponsiveShell(
      child: Scaffold(
        body: VideoBackground(
          webMaxWidth: WebCentered.page,
          assetPath: 'assets/images/background.mp4',
          overlayOpacity: 0.35,
          cardMargin: const EdgeInsets.all(14),
          cardRadius: 32,
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 22),
            child: Column(
              children: [
                const SizedBox(height: 32),

                Expanded(
                  flex: 6,
                  // 17.x: bigger logo, centred in its area (no downward offset).
                  child: LayoutBuilder(
                    builder: (context, box) {
                      final side = [box.maxHeight * 0.9, box.maxWidth * 0.85, 380.0]
                          .reduce((a, b) => a < b ? a : b);
                      // Round 19c (web): same logo size, sitting at the bottom of
                      // its area so it is close to the text below it.
                      final web = ResponsiveShell.isWebPreview(context);
                      return Align(
                          alignment: web ? Alignment.bottomCenter : Alignment.center,
                          child: Container(
                            width: side,
                            height: side,
                            decoration: BoxDecoration(
                              color: Colors.white,
                              borderRadius: BorderRadius.circular(24),
                              border: Border.all(
                                color: const Color(0xFF5DCAA5).withOpacity(.75),
                                width: 1.4,
                              ),
                              boxShadow: [
                                BoxShadow(
                                  color: Colors.black.withOpacity(.16),
                                  blurRadius: 18,
                                  offset: const Offset(0, 9),
                                ),
                              ],
                            ),
                            clipBehavior: Clip.antiAlias,
                            child: Image.asset(
                              'assets/images/logo.png',
                              fit: BoxFit.contain,
                            ),
                          ),
                      );
                    },
                  ),
                ),

                Expanded(
                  flex: 4,
                  child: Padding(
                    padding: const EdgeInsets.only(bottom: 25),
                    child: Transform.translate(
                      offset: Offset(0, ResponsiveShell.isWebPreview(context) ? 0 : -46),
                      child: Column(
                        mainAxisAlignment: ResponsiveShell.isWebPreview(context) ? MainAxisAlignment.start : MainAxisAlignment.center,
                        children: [
                          if (ResponsiveShell.isWebPreview(context)) const SizedBox(height: 28),
                          Text(
                            "Want to discover best hostels?",
                            textAlign: TextAlign.center,
                            style: GoogleFonts.dmSans(
                              color: Colors.white,
                              fontSize: 22,
                              fontWeight: FontWeight.w700,
                            ),
                          ),
                          const SizedBox(height: 18),

                          ThreeDContainer(
                            borderRadius: 34,
                            child: SizedBox(
                              height: 58,
                              child: ElevatedButton(
                                style: ElevatedButton.styleFrom(
                                  backgroundColor: teal,
                                  foregroundColor: Colors.white,
                                  elevation: 0,
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 34,
                                  ),
                                  shape: RoundedRectangleBorder(
                                    borderRadius: BorderRadius.circular(34),
                                  ),
                                ),
                                onPressed: () {
                                  Navigator.pushReplacementNamed(
                                    context,
                                    Routes.locationAccess,
                                  );
                                },
                                child: Row(
                                  mainAxisSize: MainAxisSize.min,
                                  children: const [
                                    Text(
                                      "Start",
                                      style: TextStyle(
                                        fontSize: 22,
                                        fontWeight: FontWeight.w800,
                                      ),
                                    ),
                                    SizedBox(width: 16),
                                    CircleAvatar(
                                      radius: 16,
                                      backgroundColor: Colors.white,
                                      child: Icon(
                                        Icons.arrow_forward,
                                        size: 20,
                                        color: teal,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),

                const SizedBox(height: 20),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
