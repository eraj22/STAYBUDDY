import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../api.dart';
import '../theme.dart';
import '../widgets/responsive_shell.dart';
import '../widgets/video_background.dart';

class StudentMessTimetableScreen extends StatefulWidget {
  const StudentMessTimetableScreen({super.key, required this.hostelName});

  final String hostelName;

  @override
  State<StudentMessTimetableScreen> createState() =>
      _StudentMessTimetableScreenState();
}

class _StudentMessTimetableScreenState
    extends State<StudentMessTimetableScreen> {
  static const _days = <String>[
    'Monday',
    'Tuesday',
    'Wednesday',
    'Thursday',
    'Friday',
    'Saturday',
    'Sunday',
  ];

  Map<String, dynamic> _timetable = const {};
  bool _loading = true;
  String? _error;

  @override
  void initState() {
    super.initState();
    _loadTimetable();
  }

  Future<void> _loadTimetable() async {
    if (mounted) setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final data = await Api().getStudentMealTimetable();
      if (mounted) setState(() => _timetable = data);
    } catch (error) {
      if (mounted) {
        setState(() => _error = error
            .toString()
            .replaceFirst('Exception: ', ''));
      }
    } finally {
      if (mounted) setState(() => _loading = false);
    }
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
                  _header(),
                  Expanded(
                    child: Center(
                      child: SizedBox(
                        width: ResponsiveShell.isWebPreview(context)
                            ? 780
                            : double.infinity,
                        child: _loading
                            ? const Center(
                                child: CircularProgressIndicator(
                                  color: AppTheme.tealMint,
                                ),
                              )
                            : RefreshIndicator(
                                color: AppTheme.tealMint,
                                backgroundColor: const Color(0xFF064846),
                                onRefresh: _loadTimetable,
                                child: _content(),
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

  Widget _header() => Padding(
        padding: const EdgeInsets.fromLTRB(12, 8, 18, 8),
        child: Row(
          children: [
            IconButton(
              tooltip: 'Back',
              onPressed: () => Navigator.maybePop(context),
              icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
              style: IconButton.styleFrom(
                backgroundColor: const Color(0x33000000),
                minimumSize: const Size(44, 44),
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Mess TimeTable',
                    style: GoogleFonts.dmSans(
                      color: Colors.white,
                      fontSize: 18,
                      fontWeight: FontWeight.w800,
                    ),
                  ),
                  Text(
                    widget.hostelName,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: GoogleFonts.dmSans(
                      color: const Color(0xFFB7D8D4),
                      fontSize: 11,
                    ),
                  ),
                ],
              ),
            ),
            IconButton(
              tooltip: 'Refresh timetable',
              onPressed: _loading ? null : _loadTimetable,
              icon: const Icon(Icons.refresh_rounded,
                  color: AppTheme.tealMint),
            ),
          ],
        ),
      );

  Widget _content() {
    if (_error != null) {
      return ListView(
        physics: const AlwaysScrollableScrollPhysics(),
        padding: const EdgeInsets.fromLTRB(22, 30, 22, 32),
        children: [_messageCard(_error!, Icons.wifi_off_rounded)],
      );
    }

    final meals = (_timetable['meals'] as List? ?? const [])
        .whereType<Map>()
        .map((meal) => Map<String, dynamic>.from(meal))
        .toList();
    final menus = (_timetable['menu'] as List? ?? const [])
        .whereType<Map>()
        .map((entry) => Map<String, dynamic>.from(entry))
        .toList();

    if (meals.isEmpty) {
      return ListView(
        physics: const AlwaysScrollableScrollPhysics(),
        padding: const EdgeInsets.fromLTRB(22, 30, 22, 32),
        children: [
          _messageCard(
            'Meals are not offered by this hostel.',
            Icons.restaurant_menu_rounded,
          ),
        ],
      );
    }

    final today = DateTime.now().weekday;
    return ListView(
      physics: const AlwaysScrollableScrollPhysics(),
      padding: const EdgeInsets.fromLTRB(20, 12, 20, 32),
      children: [
        Container(
          padding: const EdgeInsets.all(16),
          decoration: BoxDecoration(
            gradient: const LinearGradient(
              colors: [Color(0xFF075C52), Color(0xFF063B3A)],
            ),
            borderRadius: BorderRadius.circular(22),
            border: Border.all(color: AppTheme.tealMint.withOpacity(.32)),
          ),
          child: Row(
            children: [
              Container(
                width: 48,
                height: 48,
                decoration: BoxDecoration(
                  color: AppTheme.tealMint.withOpacity(.14),
                  borderRadius: BorderRadius.circular(15),
                ),
                child: const Icon(Icons.restaurant_menu_rounded,
                    color: AppTheme.tealMint, size: 25),
              ),
              const SizedBox(width: 13),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Weekly mess timetable',
                      style: GoogleFonts.dmSans(
                        color: Colors.white,
                        fontSize: 15,
                        fontWeight: FontWeight.w800,
                      ),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      'Read-only weekly menu and serving times, maintained by hostel staff.',
                      style: GoogleFonts.dmSans(
                        color: const Color(0xFFB7D8D4),
                        fontSize: 11,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
        const SizedBox(height: 18),
        ...List.generate(
          _days.length,
          (index) => _dayCard(
            day: index + 1,
            title: _days[index],
            meals: meals,
            menus: menus,
            isToday: index + 1 == today,
          ),
        ),
      ],
    );
  }

  Widget _dayCard({
    required int day,
    required String title,
    required List<Map<String, dynamic>> meals,
    required List<Map<String, dynamic>> menus,
    required bool isToday,
  }) {
    return Container(
      margin: const EdgeInsets.only(bottom: 11),
      padding: const EdgeInsets.all(15),
      decoration: BoxDecoration(
        color: isToday ? const Color(0xD60A4C48) : const Color(0xC900292A),
        borderRadius: BorderRadius.circular(19),
        border: Border.all(
          color: isToday
              ? AppTheme.tealMint.withOpacity(.48)
              : Colors.white.withOpacity(.10),
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Expanded(
                child: Text(
                  title,
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 14,
                    fontWeight: FontWeight.w800,
                  ),
                ),
              ),
              if (isToday)
                Container(
                  padding:
                      const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                  decoration: BoxDecoration(
                    color: AppTheme.tealMint.withOpacity(.14),
                    borderRadius: BorderRadius.circular(20),
                  ),
                  child: Text(
                    'TODAY',
                    style: GoogleFonts.dmSans(
                      color: AppTheme.tealMint,
                      fontSize: 9,
                      fontWeight: FontWeight.w800,
                    ),
                  ),
                ),
            ],
          ),
          const SizedBox(height: 11),
          ...meals.map((meal) => _mealRow(day, meal, menus)),
        ],
      ),
    );
  }

  Widget _mealRow(
    int day,
    Map<String, dynamic> meal,
    List<Map<String, dynamic>> menus,
  ) {
    final mealKey = meal['key']?.toString();
    final dayMenu = menus.where((entry) {
      return int.tryParse('${entry['day_of_week']}') == day &&
          entry['meal_key']?.toString() == mealKey;
    });
    final dish = dayMenu.isEmpty
        ? ''
        : dayMenu.first['menu_text']?.toString().trim() ?? '';
    final timing = meal['timing']?.toString().trim() ?? '';
    final label = meal['label']?.toString() ?? mealKey ?? 'Meal';

    return Padding(
      padding: const EdgeInsets.only(top: 8),
      child: Container(
        width: double.infinity,
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 11),
        decoration: BoxDecoration(
          color: Colors.black.withOpacity(.13),
          borderRadius: BorderRadius.circular(13),
        ),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            SizedBox(
              width: 76,
              child: Text(
                label,
                style: GoogleFonts.dmSans(
                  color: AppTheme.tealMint,
                  fontSize: 11,
                  fontWeight: FontWeight.w800,
                ),
              ),
            ),
            const SizedBox(width: 8),
            Expanded(
              child: Text(
                dish.isEmpty ? 'Menu not posted yet' : dish,
                style: GoogleFonts.dmSans(
                  color: Colors.white,
                  fontSize: 11.5,
                  height: 1.35,
                ),
              ),
            ),
            if (timing.isNotEmpty) ...[
              const SizedBox(width: 8),
              Text(
                timing,
                textAlign: TextAlign.end,
                style: GoogleFonts.dmSans(
                  color: const Color(0xFFB7D8D4),
                  fontSize: 9.5,
                  height: 1.35,
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _messageCard(String message, IconData icon) => Container(
        padding: const EdgeInsets.all(18),
        decoration: BoxDecoration(
          color: const Color(0xCC002B2A),
          borderRadius: BorderRadius.circular(18),
          border: Border.all(color: Colors.white.withOpacity(.10)),
        ),
        child: Row(
          children: [
            Icon(icon, color: AppTheme.tealMint),
            const SizedBox(width: 12),
            Expanded(
              child: Text(
                message,
                style: GoogleFonts.dmSans(
                  color: const Color(0xFFB7D8D4),
                  fontSize: 12,
                ),
              ),
            ),
          ],
        ),
      );
}
