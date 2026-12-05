import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

enum AppPreviewMode { mobile, web }

/// Shared preview choice for every role and route in the web demo.
final ValueNotifier<AppPreviewMode> appPreviewMode =
    ValueNotifier<AppPreviewMode>(AppPreviewMode.mobile);

/// Shows the full StayBuddy route tree in a phone mockup or a desktop canvas.
/// Nested uses are intentionally transparent, so one global switch controls
/// student, parent, warden and owner screens together.
class ResponsiveShell extends StatelessWidget {
  final Widget child;
  final bool forcePhoneFrame;

  const ResponsiveShell({
    super.key,
    required this.child,
    this.forcePhoneFrame = false,
  });

  static const double _phoneWidth = 402;
  static const double _phoneHeight = 874;

  static bool isWebPreview(BuildContext context) =>
      _ResponsiveShellScope.maybeOf(context)?.mode == AppPreviewMode.web;

  @override
  Widget build(BuildContext context) {
    if (_ResponsiveShellScope.maybeOf(context) != null) return child;

    // Native mobile always uses its actual device size. The preview control
    // is for the browser presentation used during reviews and demonstrations.
    if (!kIsWeb && !forcePhoneFrame) {
      return _ResponsiveShellScope(
        mode: AppPreviewMode.mobile,
        child: child,
      );
    }

    return ValueListenableBuilder<AppPreviewMode>(
      valueListenable: appPreviewMode,
      builder: (context, mode, _) {
        final size = MediaQuery.sizeOf(context);
        if (mode == AppPreviewMode.web && !forcePhoneFrame) {
          return _webCanvas(context, size);
        }
        if (size.width < 700 && !forcePhoneFrame) {
          return _smallWindow(context, mode);
        }
        return _mobileCanvas(context, size, mode);
      },
    );
  }

  // A phone-sized browser shows the app full screen. The preview switch is
  // left out here: it would float over each screen's top-right menu button,
  // and a desktop preview makes no sense on a phone-width window.
  Widget _smallWindow(BuildContext context, AppPreviewMode mode) => Scaffold(
        backgroundColor: const Color(0xFFF3F6F7),
        body: _ResponsiveShellScope(mode: mode, child: child),
      );

  Widget _mobileCanvas(
    BuildContext context,
    Size size,
    AppPreviewMode mode,
  ) {
    final availableHeight = size.height - 64;
    final frameHeight = availableHeight < _phoneHeight
        ? availableHeight
        : _phoneHeight;
    final frameWidth = frameHeight * (_phoneWidth / _phoneHeight);

    return Scaffold(
      backgroundColor: const Color(0xFFF3F6F7),
      body: Stack(
        children: [
          Center(
            child: Container(
              width: frameWidth,
              height: frameHeight,
              clipBehavior: Clip.antiAlias,
              decoration: BoxDecoration(
                borderRadius: BorderRadius.circular(40),
                border: Border.all(color: Colors.black, width: 8),
                boxShadow: [
                  BoxShadow(
                    color: Colors.black.withOpacity(.28),
                    blurRadius: 42,
                    spreadRadius: 2,
                    offset: const Offset(0, 18),
                  ),
                ],
              ),
              child: _ResponsiveShellScope(mode: mode, child: child),
            ),
          ),
          Positioned(
            top: 18,
            right: 20,
            child: SafeArea(child: _PreviewSwitch(mode: mode)),
          ),
        ],
      ),
    );
  }

  Widget _webCanvas(BuildContext context, Size size) => Scaffold(
        backgroundColor: const Color(0xFFF3F6F7),
        body: Column(
          children: [
            Container(
              height: 72,
              padding: EdgeInsets.symmetric(horizontal: size.width < 600 ? 12 : 34),
              decoration: BoxDecoration(
                color: Colors.white,
                border: Border(
                  bottom: BorderSide(color: Colors.blueGrey.withOpacity(.12)),
                ),
              ),
              child: Row(
                children: [
                  Container(
                    width: 38,
                    height: 38,
                    decoration: BoxDecoration(
                      color: const Color(0xFF087B78).withOpacity(.1),
                      borderRadius: BorderRadius.circular(12),
                    ),
                    child: const Icon(Icons.apartment_rounded,
                        color: Color(0xFF087B78)),
                  ),
                  const SizedBox(width: 12),
                  const Text(
                    'StayBuddy',
                    style: TextStyle(
                      color: Color(0xFF123536),
                      fontSize: 20,
                      fontWeight: FontWeight.w800,
                    ),
                  ),
                  if (size.width >= 600) const SizedBox(width: 14),
                  if (size.width >= 600) Container(
                    padding:
                        const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                    decoration: BoxDecoration(
                      color: const Color(0xFFE8F4F2),
                      borderRadius: BorderRadius.circular(20),
                    ),
                    child: const Text(
                      'WEB PREVIEW',
                      style: TextStyle(
                        color: Color(0xFF087B78),
                        fontSize: 9,
                        fontWeight: FontWeight.w800,
                        letterSpacing: .6,
                      ),
                    ),
                  ),
                  const Spacer(),
                  if (size.width >= 600) const Text(
                    'Preview as',
                    style: TextStyle(color: Color(0xFF627779), fontSize: 12),
                  ),
                  if (size.width >= 600) const SizedBox(width: 10),
                  _PreviewSwitch(mode: AppPreviewMode.web, compact: size.width < 600),
                ],
              ),
            ),
            Expanded(
              child: SizedBox(
                width: double.infinity,
                height: size.height - 72,
                child: _ResponsiveShellScope(
                  mode: AppPreviewMode.web,
                  // Small text is hard to read on a desktop screen: enlarge it
                  // a little in the web view (large text stays as it is).
                  child: MediaQuery(
                    data: MediaQuery.of(context).copyWith(textScaler: const _WebTextScaler()),
                    child: child,
                  ),
                ),
              ),
            ),
          ],
        ),
      );
}

class _PreviewSwitch extends StatelessWidget {
  const _PreviewSwitch({required this.mode, this.compact = false});

  final AppPreviewMode mode;
  final bool compact;

  @override
  Widget build(BuildContext context) => Container(
        padding: const EdgeInsets.all(3),
        decoration: BoxDecoration(
          color: Colors.white,
          borderRadius: BorderRadius.circular(14),
          border: Border.all(color: const Color(0xFFDCE6E7)),
          boxShadow: [
            BoxShadow(
              color: Colors.black.withOpacity(.1),
              blurRadius: 14,
              offset: const Offset(0, 4),
            ),
          ],
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            _option(
              context,
              AppPreviewMode.mobile,
              Icons.smartphone_rounded,
              compact ? 'M' : 'Mobile',
            ),
            _option(
              context,
              AppPreviewMode.web,
              Icons.desktop_windows_rounded,
              compact ? 'W' : 'Web',
            ),
          ],
        ),
      );

  Widget _option(
    BuildContext context,
    AppPreviewMode value,
    IconData icon,
    String label,
  ) {
    final selected = mode == value;
    return Semantics(
      button: true,
      selected: selected,
      label: '${value == AppPreviewMode.mobile ? 'Mobile' : 'Web'} preview',
      child: InkWell(
        borderRadius: BorderRadius.circular(11),
        onTap: () => appPreviewMode.value = value,
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 180),
          padding: EdgeInsets.symmetric(
            horizontal: label.length == 1 ? 11 : 12,
            vertical: 9,
          ),
          decoration: BoxDecoration(
            color: selected ? const Color(0xFF087B78) : Colors.transparent,
            borderRadius: BorderRadius.circular(11),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(icon,
                  size: 16,
                  color: selected ? Colors.white : const Color(0xFF496466)),
              if (label.length > 1) ...[
                const SizedBox(width: 6),
                Text(
                  label,
                  style: TextStyle(
                    color: selected ? Colors.white : const Color(0xFF496466),
                    fontSize: 11,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ],
              if (label.length == 1)
                Padding(
                  padding: const EdgeInsets.only(left: 3),
                  child: Text(
                    label,
                    style: TextStyle(
                      color: selected ? Colors.white : const Color(0xFF496466),
                      fontSize: 10,
                      fontWeight: FontWeight.w800,
                    ),
                  ),
                ),
            ],
          ),
        ),
      ),
    );
  }
}

class _ResponsiveShellScope extends InheritedWidget {
  const _ResponsiveShellScope({required this.mode, required super.child});

  final AppPreviewMode mode;

  static _ResponsiveShellScope? maybeOf(BuildContext context) =>
      context.dependOnInheritedWidgetOfExactType<_ResponsiveShellScope>();

  @override
  bool updateShouldNotify(_ResponsiveShellScope oldWidget) =>
      mode != oldWidget.mode;
}

/// Web view only: small fonts grow (11 → ~13, 13 → ~14.5), fonts of 18 and
/// above stay the same size.
class _WebTextScaler extends TextScaler {
  const _WebTextScaler();

  @override
  double scale(double fontSize) => fontSize >= 18 ? fontSize : fontSize + (18 - fontSize) * 0.3;

  @override
  // ignore: deprecated_member_use
  double get textScaleFactor => 1.15;

  @override
  bool operator ==(Object other) => other is _WebTextScaler;

  @override
  int get hashCode => 7231;
}
