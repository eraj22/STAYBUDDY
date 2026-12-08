import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../api.dart';
import '../theme.dart';
import '../widgets/responsive_shell.dart';
import '../widgets/video_background.dart';
import '../widgets/compact_date_picker.dart';

class StudentAnnouncementsScreen extends StatefulWidget {
  const StudentAnnouncementsScreen({
    super.key,
    required this.hostelId,
    required this.hostelName,
    this.loadRows,
  });

  final int hostelId;
  final String hostelName;

  /// Optional loader used by other portals (e.g. the parent portal) that
  /// fetch announcements from a different endpoint. Rows are not filtered by
  /// [hostelId] when this is given.
  final Future<List<dynamic>> Function()? loadRows;

  @override
  State<StudentAnnouncementsScreen> createState() =>
      _StudentAnnouncementsScreenState();
}

class _StudentAnnouncementsScreenState
    extends State<StudentAnnouncementsScreen> {
  List<Map<String, dynamic>> _announcements = const [];
  DateTime _selectedDate = DateUtils.dateOnly(DateTime.now());
  bool _loading = true;
  String? _error;

  @override
  void initState() {
    super.initState();
    _loadAnnouncements();
  }

  Future<void> _loadAnnouncements() async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final custom = widget.loadRows;
      final rows = custom != null ? await custom() : await Api().getAnnouncements();
      final announcements = rows
          .whereType<Map>()
          .map((row) => Map<String, dynamic>.from(row))
          .where((row) => custom != null || _asInt(row['hostel_id']) == widget.hostelId)
          .toList()
        ..sort((a, b) => _createdAt(b).compareTo(_createdAt(a)));
      if (mounted) setState(() => _announcements = announcements);
    } catch (error) {
      if (mounted) {
        setState(() => _error = error.toString().replaceFirst('Exception: ', ''));
      }
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  int _asInt(dynamic value) => value is int ? value : int.tryParse('$value') ?? 0;

  DateTime _createdAt(Map<String, dynamic> item) =>
      DateTime.tryParse(item['created_at']?.toString() ?? '')?.toLocal() ??
      DateTime(1970);

  List<Map<String, dynamic>> get _announcementsForDate => _announcements
      .where((item) => DateUtils.isSameDay(_createdAt(item), _selectedDate))
      .toList();

  bool get _isToday => DateUtils.isSameDay(_selectedDate, DateTime.now());

  void _moveDate(int days) {
    final nextDate = _selectedDate.add(Duration(days: days));
    final today = DateUtils.dateOnly(DateTime.now());
    if (nextDate.isAfter(today)) return;
    setState(() => _selectedDate = nextDate);
  }

  Future<void> _chooseDate() async {
    final today = DateUtils.dateOnly(DateTime.now());
    final picked = await showCompactDatePicker(
      context: context,
      initialDate: _selectedDate,
      firstDate: DateTime(2000),
      lastDate: today,
      helpText: 'Choose an announcement date',
    );
    if (picked != null && mounted) {
      setState(() => _selectedDate = DateUtils.dateOnly(picked));
    }
  }

  String _fullDateTime(DateTime date) {
    const weekdays = [
      'Monday',
      'Tuesday',
      'Wednesday',
      'Thursday',
      'Friday',
      'Saturday',
      'Sunday',
    ];
    const months = [
      'January',
      'February',
      'March',
      'April',
      'May',
      'June',
      'July',
      'August',
      'September',
      'October',
      'November',
      'December',
    ];
    final hour = date.hour % 12 == 0 ? 12 : date.hour % 12;
    final minute = date.minute.toString().padLeft(2, '0');
    final period = date.hour < 12 ? 'AM' : 'PM';
    return '${weekdays[date.weekday - 1]}, ${date.day} '
        '${months[date.month - 1]} ${date.year} · $hour:$minute $period';
  }

  @override
  Widget build(BuildContext context) => ResponsiveShell(
    child: Scaffold(
      backgroundColor: Colors.transparent,
      body: VideoBackground(
        assetPath: 'assets/images/background.mp4',
        overlayOpacity: .48,
        tintColor: AppTheme.tealDeep,
        tintOpacity: .34,
        cardMargin: const EdgeInsets.all(14),
        cardRadius: 32,
        child: SafeArea(
          child: Column(
            children: [
              Padding(
                padding: const EdgeInsets.fromLTRB(20, 14, 20, 0),
                child: Row(
                  children: [
                    _circleButton(
                      icon: Icons.arrow_back_rounded,
                      tooltip: 'Back',
                      onPressed: () => Navigator.pop(context),
                    ),
                    const SizedBox(width: 12),
                    Expanded(
                      child: Text(
                        'Hostel announcements',
                        style: GoogleFonts.dmSans(
                          color: Colors.white,
                          fontSize: 16,
                          fontWeight: FontWeight.w800,
                        ),
                      ),
                    ),
                    _circleButton(
                      icon: Icons.refresh_rounded,
                      tooltip: 'Refresh announcements',
                      onPressed: _loadAnnouncements,
                    ),
                  ],
                ),
              ),
              Expanded(
                child: Center(
                  child: SizedBox(
                    width: ResponsiveShell.isWebPreview(context)
                        ? 900
                        : double.infinity,
                    child: RefreshIndicator(
                      color: AppTheme.tealMint,
                      onRefresh: _loadAnnouncements,
                      child: ListView(
                        padding: const EdgeInsets.fromLTRB(20, 14, 20, 32),
                        children: [
                const SizedBox(height: 26),
                Text(
                  'Hostel announcements',
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 28,
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const SizedBox(height: 5),
                Text(
                  widget.hostelName,
                  style: GoogleFonts.dmSans(
                    color: const Color(0xFF9FC1BE),
                    fontSize: 12,
                  ),
                ),
                const SizedBox(height: 20),
                _dateCard(),
                const SizedBox(height: 22),
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        _isToday ? 'Today’s announcements' : 'Announcements',
                        style: GoogleFonts.dmSans(
                          color: Colors.white,
                          fontSize: 18,
                          fontWeight: FontWeight.w800,
                        ),
                      ),
                    ),
                    Text(
                      '${_announcementsForDate.length} ${_announcementsForDate.length == 1 ? 'notice' : 'notices'}',
                      style: GoogleFonts.dmSans(
                        color: AppTheme.tealMint,
                        fontSize: 11,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 5),
                Text(
                  _fullDateTime(_selectedDate).split(' · ').first,
                  style: GoogleFonts.dmSans(
                    color: const Color(0xFF9FC1BE),
                    fontSize: 11,
                  ),
                ),
                const SizedBox(height: 12),
                if (_loading)
                  const Padding(
                    padding: EdgeInsets.all(30),
                    child: Center(
                      child: CircularProgressIndicator(color: AppTheme.tealMint),
                    ),
                  )
                else if (_error != null)
                  _messageCard(_error!, isError: true)
                else if (_announcementsForDate.isEmpty)
                  _messageCard(
                    _isToday
                        ? 'No announcements have been posted today.'
                        : 'No announcements were posted on this date.',
                  )
                else
                  ..._announcementsForDate.map(_announcementCard),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    ),
  );

  Widget _circleButton({
    required IconData icon,
    required String tooltip,
    required VoidCallback onPressed,
  }) =>
      IconButton(
        tooltip: tooltip,
        onPressed: onPressed,
        style: IconButton.styleFrom(
          backgroundColor: Colors.white.withOpacity(.09),
          side: BorderSide(color: Colors.white.withOpacity(.12)),
          fixedSize: const Size(44, 44),
        ),
        icon: Icon(icon, color: Colors.white),
      );

  Widget _dateCard() => Container(
    padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 10),
    decoration: BoxDecoration(
      color: const Color(0xD6003432),
      borderRadius: BorderRadius.circular(20),
      border: Border.all(color: AppTheme.tealMint.withOpacity(.22)),
    ),
    child: Row(
      children: [
        IconButton(
          tooltip: 'Previous day',
          onPressed: () => _moveDate(-1),
          icon: const Icon(Icons.chevron_left_rounded),
          color: AppTheme.tealMint,
        ),
        Expanded(
          child: InkWell(
            onTap: _chooseDate,
            borderRadius: BorderRadius.circular(12),
            child: Padding(
              padding: const EdgeInsets.symmetric(vertical: 5),
              child: Column(
                children: [
                  Row(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      const Icon(
                        Icons.calendar_month_rounded,
                        color: AppTheme.tealMint,
                        size: 16,
                      ),
                      const SizedBox(width: 7),
                      Flexible(
                        child: Text(
                          _fullDateTime(_selectedDate).split(' · ').first,
                          textAlign: TextAlign.center,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: GoogleFonts.dmSans(
                            color: Colors.white,
                            fontWeight: FontWeight.w800,
                            fontSize: 13,
                          ),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 3),
                  Text(
                    'Daily hostel announcements · Tap to choose a date',
                    textAlign: TextAlign.center,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: GoogleFonts.dmSans(
                      color: const Color(0xFF9FC1BE),
                      fontSize: 9,
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
        IconButton(
          tooltip: 'Next day',
          onPressed: _isToday ? null : () => _moveDate(1),
          icon: const Icon(Icons.chevron_right_rounded),
          color: AppTheme.tealMint,
          disabledColor: Colors.white24,
        ),
      ],
    ),
  );

  Widget _announcementCard(Map<String, dynamic> item) {
    final createdAt = _createdAt(item);
    final title = item['title']?.toString().trim() ?? '';
    final body = item['body']?.toString().trim() ?? '';
    return Container(
      margin: const EdgeInsets.only(bottom: 12),
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: const Color(0xD6002929),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: AppTheme.tealMint.withOpacity(.2)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Container(
                width: 42,
                height: 42,
                decoration: BoxDecoration(
                  color: AppTheme.tealMint.withOpacity(.13),
                  borderRadius: BorderRadius.circular(13),
                ),
                child: const Icon(Icons.campaign_rounded, color: AppTheme.tealMint),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Text(
                  title.isEmpty ? 'Hostel announcement' : title,
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 16,
                    fontWeight: FontWeight.w800,
                  ),
                ),
              ),
            ],
          ),
          if (body.isNotEmpty) ...[
            const SizedBox(height: 12),
            Text(
              body,
              style: GoogleFonts.dmSans(
                color: const Color(0xFFD0E8E5),
                fontSize: 13,
                height: 1.45,
              ),
            ),
          ],
          const SizedBox(height: 13),
          Row(
            children: [
              const Icon(Icons.schedule_rounded, color: AppTheme.tealMint, size: 15),
              const SizedBox(width: 7),
              Expanded(
                child: Text(
                  _fullDateTime(createdAt),
                  style: GoogleFonts.dmSans(
                    color: const Color(0xFF85B8B2),
                    fontSize: 10,
                    height: 1.3,
                  ),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _messageCard(String message, {bool isError = false}) => Container(
    width: double.infinity,
    padding: const EdgeInsets.all(17),
    decoration: BoxDecoration(
      color: const Color(0xD6002929),
      borderRadius: BorderRadius.circular(18),
      border: Border.all(
        color: (isError ? const Color(0xFFFF7777) : AppTheme.tealMint)
            .withOpacity(.22),
      ),
    ),
    child: Row(
      children: [
        Icon(
          isError ? Icons.error_outline_rounded : Icons.event_available_rounded,
          color: isError ? const Color(0xFFFF8989) : AppTheme.tealMint,
        ),
        const SizedBox(width: 11),
        Expanded(
          child: Text(
            message,
            style: GoogleFonts.dmSans(
              color: const Color(0xFFD0E8E5),
              fontSize: 12,
            ),
          ),
        ),
        if (isError)
          IconButton(
            onPressed: _loadAnnouncements,
            icon: const Icon(Icons.refresh_rounded, color: AppTheme.tealMint),
          ),
      ],
    ),
  );
}
