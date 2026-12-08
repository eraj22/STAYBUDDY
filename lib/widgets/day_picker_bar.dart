import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../theme.dart';
import 'compact_date_picker.dart';

/// "‹  📅 Tuesday, 8 December 2026  ›" bar used to browse records day by day
/// (attendance, announcements, notifications). Future days cannot be chosen.
class DayPickerBar extends StatelessWidget {
  const DayPickerBar({
    super.key,
    required this.date,
    required this.onChanged,
    this.caption = 'Tap to choose a date',
    this.helpText = 'Choose a date',
  });

  final DateTime date;
  final ValueChanged<DateTime> onChanged;
  final String caption;
  final String helpText;

  static const _weekdays = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
  static const _months = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];

  /// "Tue, 8 Dec 2026" for narrow (phone) layouts.
  static String shortLabel(DateTime d) => '${_weekdays[d.weekday - 1].substring(0, 3)}, ${d.day} ${_months[d.month - 1].substring(0, 3)} ${d.year}';

  static String label(DateTime d) => '${_weekdays[d.weekday - 1]}, ${d.day} ${_months[d.month - 1]} ${d.year}';

  bool get _isToday => DateUtils.isSameDay(date, DateTime.now());

  Future<void> _pick(BuildContext context) async {
    final picked = await showCompactDatePicker(
      context: context,
      initialDate: date,
      firstDate: DateTime(2000),
      lastDate: DateUtils.dateOnly(DateTime.now()),
      helpText: helpText,
    );
    if (picked != null) onChanged(DateUtils.dateOnly(picked));
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(builder: (context, box) => _bar(context, narrow: box.maxWidth < 420));
  }

  Widget _bar(BuildContext context, {required bool narrow}) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 8),
      decoration: BoxDecoration(
        color: const Color(0xD6003432),
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: AppTheme.tealMint.withOpacity(.22)),
      ),
      child: Row(children: [
        IconButton(
          tooltip: 'Previous day',
          onPressed: () => onChanged(DateUtils.dateOnly(date.subtract(const Duration(days: 1)))),
          icon: const Icon(Icons.chevron_left_rounded),
          color: AppTheme.tealMint,
        ),
        Expanded(
          child: InkWell(
            onTap: () => _pick(context),
            borderRadius: BorderRadius.circular(12),
            child: Padding(
              padding: const EdgeInsets.symmetric(vertical: 5),
              child: Column(children: [
                Row(mainAxisAlignment: MainAxisAlignment.center, children: [
                  const Icon(Icons.calendar_month_rounded, color: AppTheme.tealMint, size: 16),
                  const SizedBox(width: 7),
                  Flexible(
                    child: Text(
                      narrow ? shortLabel(date) : label(date),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      textAlign: TextAlign.center,
                      style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 13),
                    ),
                  ),
                ]),
                const SizedBox(height: 3),
                Text(
                  narrow ? 'Tap to choose a date' : caption,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.dmSans(color: const Color(0xBFD0E8E5), fontSize: 10),
                ),
              ]),
            ),
          ),
        ),
        IconButton(
          tooltip: 'Next day',
          onPressed: _isToday ? null : () => onChanged(DateUtils.dateOnly(date.add(const Duration(days: 1)))),
          icon: const Icon(Icons.chevron_right_rounded),
          color: AppTheme.tealMint,
          disabledColor: Colors.white24,
        ),
      ]),
    );
  }
}
