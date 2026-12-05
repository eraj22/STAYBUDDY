import 'dart:math' as math;

import 'package:flutter/material.dart';

import 'responsive_shell.dart';

/// Web view only: centres a page's content in one column, the way the parent
/// portal does (900 px for ordinary pages, 1120 px for home dashboards).
/// On the phone layout the child is returned unchanged.
class WebCentered extends StatelessWidget {
  const WebCentered({super.key, required this.child, this.maxWidth = WebCentered.page});

  /// Width of ordinary pages in every portal (parent portal included).
  static const double page = 900;

  /// Width of the parent portal's home dashboard.
  static const double dashboard = 1120;

  final Widget child;
  final double maxWidth;

  @override
  Widget build(BuildContext context) {
    if (!ResponsiveShell.isWebPreview(context)) return child;
    return LayoutBuilder(builder: (context, box) {
      final width = box.maxWidth.isFinite ? math.min(maxWidth, box.maxWidth) : maxWidth;
      return Align(alignment: Alignment.topCenter, child: SizedBox(width: width, child: child));
    });
  }
}
