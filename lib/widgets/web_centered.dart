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

/// Web view only: keeps a floating action button at the bottom-right of the
/// centred page column instead of the far right edge of the window.
/// On the phone layout it is the normal end-float position.
FloatingActionButtonLocation webColumnFabLocation(BuildContext context, {double columnWidth = WebCentered.page}) =>
    ResponsiveShell.isWebPreview(context) ? _ColumnEndFab(columnWidth) : FloatingActionButtonLocation.endFloat;

class _ColumnEndFab extends FloatingActionButtonLocation {
  const _ColumnEndFab(this.columnWidth);
  final double columnWidth;

  @override
  Offset getOffset(ScaffoldPrelayoutGeometry geometry) {
    final base = FloatingActionButtonLocation.endFloat.getOffset(geometry);
    final width = geometry.scaffoldSize.width;
    if (width <= columnWidth) return base;
    // Column edge, minus the page card margin (14) and a normal FAB gap (16).
    final columnRight = (width + columnWidth) / 2 - 30;
    return Offset(columnRight - geometry.floatingActionButtonSize.width, base.dy);
  }
}
