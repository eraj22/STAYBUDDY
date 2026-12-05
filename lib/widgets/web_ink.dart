import 'package:flutter/material.dart';

import '../theme.dart';
import 'responsive_shell.dart';

/// Colours for pages that were designed on a light card (mobile) but sit
/// directly on the dark teal background in the web preview. On web they use
/// the parent portal's look: light text on dark, translucent dark cards.
/// On mobile they return the original light-card colours unchanged.
class WebInk {
  const WebInk._();

  static bool _web(BuildContext context) => ResponsiveShell.isWebPreview(context);

  /// Headings and main text.
  static Color primary(BuildContext context) => _web(context) ? Colors.white : AppTheme.textPrimary;

  /// Body / secondary text.
  static Color secondary(BuildContext context) => _web(context) ? const Color(0xFFD7E7E4) : AppTheme.textSecondary;

  /// Hints, captions and other quiet text.
  static Color muted(BuildContext context) => _web(context) ? const Color(0xFFB4CCC8) : AppTheme.textMuted;

  /// Accent text and icons (teal on light, mint on dark).
  static Color accent(BuildContext context) => _web(context) ? AppTheme.tealMint : AppTheme.teal;

  /// Card / tile background.
  static Color card(BuildContext context) => _web(context) ? const Color(0xB0003030) : AppTheme.card;

  /// Quiet filled surface (chips, input fills).
  static Color surface(BuildContext context) => _web(context) ? const Color(0xFF0A3C3B) : AppTheme.bg;

  /// Slightly stronger surface.
  static Color surfaceAlt(BuildContext context) => _web(context) ? const Color(0xFF0D4644) : AppTheme.bgSecondary;

  /// Card and divider borders.
  static Color border(BuildContext context) => _web(context) ? const Color(0xFF15514E) : AppTheme.border;
}
