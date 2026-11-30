import 'package:flutter/material.dart';

import '../theme.dart';

Future<DateTime?> showCompactDatePicker({
  required BuildContext context,
  required DateTime initialDate,
  required DateTime firstDate,
  required DateTime lastDate,
  required String helpText,
}) {
  return showDatePicker(
    context: context,
    initialDate: initialDate,
    firstDate: firstDate,
    lastDate: lastDate,
    helpText: helpText,
    builder: (context, child) {
      final media = MediaQuery.of(context);
      final compactWidth = (media.size.width - 32).clamp(280.0, 400.0).toDouble();
      return MediaQuery(
        data: media.copyWith(size: Size(compactWidth, media.size.height)),
        child: Center(
          child: ConstrainedBox(
            constraints: BoxConstraints(maxWidth: compactWidth),
            child: Theme(
              data: Theme.of(context).copyWith(
                colorScheme: const ColorScheme.dark(
                  primary: AppTheme.tealMint,
                  onPrimary: Color(0xFF003B38),
                  surface: Color(0xFF064846),
                  onSurface: Colors.white,
                ),
              ),
              child: child!,
            ),
          ),
        ),
      );
    },
  );
}
