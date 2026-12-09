import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../theme.dart';
import 'compact_date_picker.dart';

/// Round 18: a date slider for filtering records by a specific day or a whole
/// month. The top bar moves between months ("‹ December 2026 ›", tap to pick a
/// date) and the strip below slides through the days of that month. "Whole
/// month" shows everything in the month; a day shows only that day.
/// Days that have records ([markedDays]) get a small dot. Future days are off.
class DateMonthSlider extends StatefulWidget {
  const DateMonthSlider({
    super.key,
    required this.month,
    required this.day,
    required this.onChanged,
    this.markedDays = const {},
    this.helpText = 'Choose a date',
    this.showDays = true,
  });

  /// Round 19: false shows only the month bar (no day strip), for records
  /// that are per month such as rent. Tapping the bar then picks a month.
  final bool showDays;

  /// Any date inside the shown month.
  final DateTime month;

  /// The selected day of [month], or null for the whole month.
  final int? day;

  /// Called with the month and the chosen day (null = whole month).
  final void Function(DateTime month, int? day) onChanged;

  /// Days of [month] that have at least one record.
  final Set<int> markedDays;
  final String helpText;

  /// True when [value] falls in the selection.
  static bool matches(DateTime? value, DateTime month, int? day) {
    if (value == null) return false;
    final d = value.toLocal();
    if (d.year != month.year || d.month != month.month) return false;
    return day == null || d.day == day;
  }

  @override
  State<DateMonthSlider> createState() => _DateMonthSliderState();
}

class _DateMonthSliderState extends State<DateMonthSlider> {
  static const _months = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
  static const _weekdays = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
  static const _chipWidth = 52.0;
  static const _gap = 6.0;
  final _scroll = ScrollController();

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) => _scrollToSelection());
  }

  @override
  void didUpdateWidget(covariant DateMonthSlider oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.day != widget.day || oldWidget.month.month != widget.month.month || oldWidget.month.year != widget.month.year) {
      WidgetsBinding.instance.addPostFrameCallback((_) => _scrollToSelection());
    }
  }

  @override
  void dispose() {
    _scroll.dispose();
    super.dispose();
  }

  int get _lastDay {
    final now = DateTime.now();
    final days = DateUtils.getDaysInMonth(widget.month.year, widget.month.month);
    final current = widget.month.year == now.year && widget.month.month == now.month;
    return current ? now.day : days;
  }

  void _scrollToSelection() {
    if (!_scroll.hasClients) return;
    // Index 0 is "Whole month"; with no day chosen, show the latest days.
    final index = widget.day ?? _lastDay;
    final target = (index * (_chipWidth + _gap)) - (_scroll.position.viewportDimension / 2) + _chipWidth;
    _scroll.animateTo(target.clamp(0.0, _scroll.position.maxScrollExtent), duration: const Duration(milliseconds: 250), curve: Curves.easeOut);
  }

  bool get _isCurrentMonth {
    final now = DateTime.now();
    return widget.month.year == now.year && widget.month.month == now.month;
  }

  void _moveMonth(int delta) => widget.onChanged(DateTime(widget.month.year, widget.month.month + delta), null);

  Future<void> _pickMonth() async {
    final now = DateTime.now();
    var year = widget.month.year;
    final picked = await showDialog<DateTime>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setLocal) => AlertDialog(
          title: Row(children: [
            IconButton(color: AppTheme.tealMint, onPressed: () => setLocal(() => year--), icon: const Icon(Icons.chevron_left_rounded)),
            Expanded(child: Text('$year', textAlign: TextAlign.center)),
            IconButton(color: AppTheme.tealMint, disabledColor: Colors.white24, onPressed: year >= now.year ? null : () => setLocal(() => year++), icon: const Icon(Icons.chevron_right_rounded)),
          ]),
          content: SizedBox(
            width: 320,
            child: Wrap(spacing: 8, runSpacing: 8, children: [
              for (var m = 1; m <= 12; m++)
                SizedBox(
                  width: 92,
                  child: (year == widget.month.year && m == widget.month.month)
                      ? FilledButton(onPressed: () => Navigator.pop(ctx, DateTime(year, m)), child: Text(_months[m - 1].substring(0, 3)))
                      : OutlinedButton(
                          style: OutlinedButton.styleFrom(
                            foregroundColor: Colors.white,
                            disabledForegroundColor: Colors.white30,
                            side: BorderSide(color: AppTheme.tealMint.withValues(alpha: .55)),
                          ),
                          onPressed: (year > now.year || (year == now.year && m > now.month)) ? null : () => Navigator.pop(ctx, DateTime(year, m)),
                          child: Text(_months[m - 1].substring(0, 3)),
                        ),
                ),
            ]),
          ),
          actions: [TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Cancel'))],
        ),
      ),
    );
    if (picked != null) widget.onChanged(picked, null);
  }

  Future<void> _pick() async {
    if (!widget.showDays) return _pickMonth();
    final now = DateUtils.dateOnly(DateTime.now());
    final initial = DateTime(widget.month.year, widget.month.month, widget.day ?? 1);
    final picked = await showCompactDatePicker(
      context: context,
      initialDate: initial.isAfter(now) ? now : initial,
      firstDate: DateTime(2000),
      lastDate: now,
      helpText: widget.helpText,
    );
    if (picked != null) widget.onChanged(DateTime(picked.year, picked.month), picked.day);
  }

  Widget _chip({required String top, required String bottom, required bool selected, required bool marked, required VoidCallback onTap, double width = _chipWidth}) {
    return Padding(
      padding: const EdgeInsets.only(right: _gap),
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(14),
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 160),
          width: width,
          padding: const EdgeInsets.symmetric(vertical: 7),
          decoration: BoxDecoration(
            color: selected ? AppTheme.tealMint : const Color(0x90003030),
            borderRadius: BorderRadius.circular(14),
            border: Border.all(color: AppTheme.tealMint.withValues(alpha: selected ? 1 : .35)),
          ),
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            Text(top, style: GoogleFonts.dmSans(fontSize: 10, fontWeight: FontWeight.w600, color: selected ? const Color(0xFF003432) : const Color(0xBFD0E8E5))),
            const SizedBox(height: 2),
            Text(bottom, style: GoogleFonts.dmSans(fontSize: 14, fontWeight: FontWeight.w800, color: selected ? const Color(0xFF003432) : Colors.white)),
            const SizedBox(height: 3),
            Container(
              width: 5,
              height: 5,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: marked ? (selected ? const Color(0xFF003432) : AppTheme.tealMint) : Colors.transparent,
              ),
            ),
          ]),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final monthLabel = '${_months[widget.month.month - 1]} ${widget.month.year}';
    final lastDay = _lastDay;
    return Container(
      padding: const EdgeInsets.fromLTRB(8, 6, 8, 10),
      decoration: BoxDecoration(
        color: const Color(0xD6003432),
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: AppTheme.tealMint.withValues(alpha: .22)),
      ),
      child: Column(mainAxisSize: MainAxisSize.min, children: [
        Row(children: [
          IconButton(
            tooltip: 'Previous month',
            onPressed: () => _moveMonth(-1),
            icon: const Icon(Icons.chevron_left_rounded),
            color: AppTheme.tealMint,
          ),
          Expanded(
            child: InkWell(
              onTap: _pick,
              borderRadius: BorderRadius.circular(12),
              child: Padding(
                padding: const EdgeInsets.symmetric(vertical: 4),
                child: Column(children: [
                  Row(mainAxisAlignment: MainAxisAlignment.center, children: [
                    const Icon(Icons.calendar_month_rounded, color: AppTheme.tealMint, size: 16),
                    const SizedBox(width: 7),
                    Flexible(
                      child: Text(
                        widget.day == null ? monthLabel : '${widget.day} $monthLabel',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 13),
                      ),
                    ),
                  ]),
                  const SizedBox(height: 3),
                  Text(widget.showDays ? 'Tap to choose a date' : 'Tap to choose a month', style: GoogleFonts.dmSans(color: const Color(0xBFD0E8E5), fontSize: 10)),
                ]),
              ),
            ),
          ),
          IconButton(
            tooltip: 'Next month',
            onPressed: _isCurrentMonth ? null : () => _moveMonth(1),
            icon: const Icon(Icons.chevron_right_rounded),
            color: AppTheme.tealMint,
            disabledColor: Colors.white24,
          ),
        ]),
        if (widget.showDays) ...[
        const SizedBox(height: 6),
        SizedBox(
          height: 62,
          child: ListView(
            controller: _scroll,
            scrollDirection: Axis.horizontal,
            children: [
              _chip(
                top: 'Whole',
                bottom: 'Month',
                width: 64,
                selected: widget.day == null,
                marked: widget.markedDays.isNotEmpty,
                onTap: () => widget.onChanged(widget.month, null),
              ),
              for (var d = 1; d <= lastDay; d++)
                _chip(
                  top: _weekdays[DateTime(widget.month.year, widget.month.month, d).weekday - 1],
                  bottom: '$d',
                  selected: widget.day == d,
                  marked: widget.markedDays.contains(d),
                  onTap: () => widget.onChanged(widget.month, d),
                ),
            ],
          ),
        ),
        ],
      ]),
    );
  }
}
