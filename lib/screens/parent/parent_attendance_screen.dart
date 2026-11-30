import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:video_player/video_player.dart';
import '../../api.dart';

class ParentAttendanceScreen extends StatefulWidget {
  const ParentAttendanceScreen({super.key});

  @override
  State<ParentAttendanceScreen> createState() =>
      _ParentAttendanceScreenState();
}

class _ParentAttendanceScreenState extends State<ParentAttendanceScreen> {
  late VideoPlayerController _videoController;
  Map<String, dynamic> _child = const {};
  List<Map<String, dynamic>> _events = const [];

  static const Color background = Color(0xFF063E40);
  static const Color darkTeal = Color(0xFF074F51);
  static const Color teal = Color(0xFF0A6B6E);
  static const Color mint = Color(0xFF5DCAA5);
  static const Color green = Color(0xFF35EE96);
  static const Color red = Color(0xFFFF6B6B);
  static const Color warning = Color(0xFFFFD166);

  @override
  void initState() {
    super.initState();
    _loadAttendance();

    _videoController = VideoPlayerController.asset(
      'assets/images/background.mp4',
    )
      ..initialize().then((_) {
        if (!mounted) return;

        _videoController
          ..setLooping(true)
          ..setVolume(0)
          ..play();

        setState(() {});
      });
  }

  Future<void> _loadAttendance() async {
    try {
      final children = await Api().getParentChildren();
      if (children.isEmpty || children.first is! Map) return;
      final child = Map<String, dynamic>.from(children.first as Map);
      final studentId = int.tryParse(child['id']?.toString() ?? '');
      if (studentId == null) return;
      final events = await Api().getParentChildAttendance(
        studentId,
        from: DateTime.now().subtract(const Duration(days: 365)),
        to: DateTime.now(),
      );
      if (!mounted) return;
      setState(() {
        _child = child;
        _events = events.whereType<Map>().map((event) => Map<String, dynamic>.from(event)).toList();
      });
    } catch (_) {}
  }

  DateTime? _eventTime(Map<String, dynamic> event) => DateTime.tryParse((event['effective_occurred_at'] ?? event['occurred_at'])?.toString() ?? '')?.toLocal();
  String _direction(Map<String, dynamic> event) => (event['effective_direction'] ?? event['direction'] ?? '').toString().toLowerCase();
  bool _isToday(Map<String, dynamic> event) { final time = _eventTime(event); final now = DateTime.now(); return time != null && time.year == now.year && time.month == now.month && time.day == now.day; }
  String _time(Map<String, dynamic>? event) { final time = event == null ? null : _eventTime(event); if (time == null) return '—'; final hour = time.hour % 12 == 0 ? 12 : time.hour % 12; return '$hour:${time.minute.toString().padLeft(2, '0')} ${time.hour >= 12 ? 'PM' : 'AM'}'; }
  String _dayLabel(DateTime date) { const months = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']; return '${date.day} ${months[date.month - 1]} ${date.year}'; }
  List<Map<String, dynamic>> get _todayEvents => _events.where(_isToday).toList();
  Map<String, dynamic>? get _latestEvent => _events.isEmpty ? null : _events.first;
  String get _childName => _child['name']?.toString() ?? 'Linked student';
  String get _university => _child['university']?.toString().trim().isNotEmpty == true ? _child['university'].toString() : 'University not provided';

  @override
  void dispose() {
    _videoController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: background,
      body: Stack(
        children: [
          _buildBackground(),

          Positioned.fill(
            child: Container(
              color: Colors.black.withOpacity(.46),
            ),
          ),

          SafeArea(
            child: Column(
              children: [
                _buildTopBar(),

                Expanded(
                  child: SingleChildScrollView(
                    physics: const BouncingScrollPhysics(),
                    padding: const EdgeInsets.fromLTRB(
                      18,
                      10,
                      18,
                      30,
                    ),
                    child: Center(
                      child: ConstrainedBox(
                        constraints: const BoxConstraints(
                          maxWidth: 600,
                        ),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            _buildCurrentStatusCard(),

                            const SizedBox(height: 20),

                            _sectionTitle(
                              'Today',
                              'Latest hostel entry and exit activity',
                            ),

                            const SizedBox(height: 12),

                            _buildTodayActivity(),

                            const SizedBox(height: 20),

                            _sectionTitle(
                              'Recent Attendance',
                              'Previous IN / OUT records',
                            ),

                            const SizedBox(height: 12),

                            _buildAttendanceHistory(),
                          ],
                        ),
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildBackground() {
    if (!_videoController.value.isInitialized) {
      return const Positioned.fill(
        child: ColoredBox(
          color: background,
        ),
      );
    }

    return Positioned.fill(
      child: FittedBox(
        fit: BoxFit.cover,
        child: SizedBox(
          width: _videoController.value.size.width,
          height: _videoController.value.size.height,
          child: VideoPlayer(_videoController),
        ),
      ),
    );
  }

  Widget _buildTopBar() {
    return Padding(
      padding: const EdgeInsets.fromLTRB(
        10,
        8,
        18,
        8,
      ),
      child: Row(
        children: [
          IconButton(
            onPressed: () => Navigator.pop(context),
            icon: const Icon(
              Icons.arrow_back_ios_new_rounded,
              color: Colors.white,
              size: 20,
            ),
          ),

          const SizedBox(width: 4),

          Expanded(
            child: Text(
              'Attendance',
              overflow: TextOverflow.ellipsis,
              style: GoogleFonts.dmSans(
                color: Colors.white,
                fontSize: 18,
                fontWeight: FontWeight.w700,
              ),
            ),
          ),

          Container(
            width: 42,
            height: 42,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: Colors.white.withOpacity(.07),
              border: Border.all(
                color: mint.withOpacity(.14),
              ),
            ),
            child: const Icon(
              Icons.fact_check_outlined,
              color: mint,
              size: 21,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildCurrentStatusCard() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(20),
      decoration: BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [
            const Color(0xFF00645E).withOpacity(.96),
            const Color(0xFF003B3B).withOpacity(.96),
          ],
        ),
        borderRadius: BorderRadius.circular(28),
        border: Border.all(
          color: mint.withOpacity(.20),
        ),
        boxShadow: [
          BoxShadow(
            color: teal.withOpacity(.12),
            blurRadius: 25,
            spreadRadius: 1,
          ),
        ],
      ),
      child: Column(
        children: [
          Row(
            children: [
              Container(
                width: 66,
                height: 66,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  color: Colors.white.withOpacity(.09),
                  border: Border.all(
                    color: mint.withOpacity(.7),
                  ),
                ),
                child: const Icon(
                  Icons.person_rounded,
                  color: Colors.white,
                  size: 40,
                ),
              ),

              const SizedBox(width: 14),

              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      _childName,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: Colors.white,
                        fontSize: 20,
                        fontWeight: FontWeight.w800,
                      ),
                    ),

                    const SizedBox(height: 4),

                    Text(
                      _university,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: mint,
                        fontSize: 11.5,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),

          const SizedBox(height: 18),

          Container(
            width: double.infinity,
            padding: const EdgeInsets.all(15),
            decoration: BoxDecoration(
              color: green.withOpacity(.10),
              borderRadius: BorderRadius.circular(17),
              border: Border.all(
                color: green.withOpacity(.22),
              ),
            ),
            child: Row(
              children: [
                Container(
                  width: 10,
                  height: 10,
                  decoration: const BoxDecoration(
                    color: green,
                    shape: BoxShape.circle,
                  ),
                ),

                const SizedBox(width: 9),

                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        _latestEvent == null
                            ? 'No attendance scan recorded'
                            : _direction(_latestEvent!) == 'in'
                                ? 'Currently inside hostel'
                                : 'Currently outside hostel',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: GoogleFonts.dmSans(
                          color: Colors.white,
                          fontSize: 12.5,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      const SizedBox(height: 2),
                      Text(
                        _latestEvent == null
                            ? 'No gate activity has been recorded yet.'
                            : 'Last scan: ${_time(_latestEvent)}',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: GoogleFonts.dmSans(
                          color: Colors.white.withOpacity(0.45),
                          fontSize: 10.5,
                        ),
                      ),
                    ],
                  ),
                ),

                Text(
                  _latestEvent == null ? '—' : _direction(_latestEvent!).toUpperCase(),
                  style: GoogleFonts.dmSans(
                    color: green,
                    fontSize: 13,
                    fontWeight: FontWeight.w800,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _sectionTitle(
    String title,
    String subtitle,
  ) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          title,
          style: GoogleFonts.dmSans(
            color: Colors.white,
            fontSize: 18,
            fontWeight: FontWeight.w800,
          ),
        ),
        const SizedBox(height: 2),
        Text(
          subtitle,
          style: GoogleFonts.dmSans(
            color: Colors.white38,
            fontSize: 11,
          ),
        ),
      ],
    );
  }

  Widget _buildTodayActivity() {
    if (_todayEvents.isEmpty) {
      return _glassCard(
        child: Text(
          'No attendance scan has been recorded today.',
          style: GoogleFonts.dmSans(color: Colors.white60, fontSize: 12),
        ),
      );
    }
    return _glassCard(
      child: Column(
        children: List.generate(_todayEvents.length, (index) {
          final event = _todayEvents[index];
          final inside = _direction(event) == 'in';
          return Column(children: [
            if (index > 0) _divider(),
            _activityItem(
              icon: inside ? Icons.login_rounded : Icons.logout_rounded,
              iconColor: inside ? green : red,
              title: inside ? 'Entered Hostel' : 'Left Hostel',
              time: _time(event),
              subtitle: event['entry_point']?.toString() ?? 'Hostel gate',
              status: inside ? 'IN' : 'OUT',
              statusColor: inside ? green : red,
            ),
          ]);
        }),
      ),
    );
  }

  Widget _buildAttendanceHistory() {
    final grouped = <String, List<Map<String, dynamic>>>{};
    for (final event in _events) {
      final time = _eventTime(event);
      if (time == null || _isToday(event)) continue;
      (grouped['${time.year}-${time.month}-${time.day}'] ??= []).add(event);
    }
    if (grouped.isEmpty) {
      return _glassCard(
        child: Text(
          'No earlier attendance records are available.',
          style: GoogleFonts.dmSans(color: Colors.white60, fontSize: 12),
        ),
      );
    }
    return Column(
      children: grouped.values.map((dayEvents) {
        final latest = dayEvents.first;
        final lastDirection = _direction(latest);
        final inEvent = dayEvents.firstWhere(
          (event) => _direction(event) == 'in',
          orElse: () => const {},
        );
        final outEvent = dayEvents.firstWhere(
          (event) => _direction(event) == 'out',
          orElse: () => const {},
        );
        return Padding(
          padding: const EdgeInsets.only(bottom: 10),
          child: _attendanceDayCard(
            date: _dayLabel(_eventTime(latest)!),
            inTime: _time(inEvent),
            outTime: _time(outEvent),
            finalStatus: lastDirection.isEmpty ? '—' : lastDirection.toUpperCase(),
            finalColor: lastDirection == 'in' ? green : red,
          ),
        );
      }).toList(),
    );
  }

  Widget _attendanceDayCard({
    required String date,
    required String inTime,
    required String outTime,
    required String finalStatus,
    required Color finalColor,
  }) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(15),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(.32),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(
          color: mint.withOpacity(.10),
        ),
      ),
      child: Column(
        children: [
          Row(
            children: [
              Expanded(
                child: Text(
                  date,
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 13,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
              Container(
                padding: const EdgeInsets.symmetric(
                  horizontal: 10,
                  vertical: 5,
                ),
                decoration: BoxDecoration(
                  color: finalColor.withOpacity(.10),
                  borderRadius: BorderRadius.circular(20),
                ),
                child: Text(
                  finalStatus,
                  style: GoogleFonts.dmSans(
                    color: finalColor,
                    fontSize: 9.5,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
            ],
          ),

          const SizedBox(height: 14),

          Row(
            children: [
              Expanded(
                child: _timeBox(
                  icon: Icons.login_rounded,
                  title: 'IN',
                  time: inTime,
                  color: green,
                ),
              ),

              const SizedBox(width: 10),

              Expanded(
                child: _timeBox(
                  icon: Icons.logout_rounded,
                  title: 'OUT',
                  time: outTime,
                  color: red,
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _timeBox({
    required IconData icon,
    required String title,
    required String time,
    required Color color,
  }) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: 12,
        vertical: 11,
      ),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(.10),
        borderRadius: BorderRadius.circular(14),
      ),
      child: Row(
        children: [
          Icon(
            icon,
            color: color,
            size: 18,
          ),
          const SizedBox(width: 8),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  title,
                  style: GoogleFonts.dmSans(
                    color: color,
                    fontSize: 9.5,
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const SizedBox(height: 2),
                Text(
                  time,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 11.5,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _activityItem({
    required IconData icon,
    required Color iconColor,
    required String title,
    required String time,
    required String subtitle,
    required String status,
    required Color statusColor,
  }) {
    return Padding(
      padding: const EdgeInsets.symmetric(
        vertical: 12,
      ),
      child: Row(
        children: [
          Container(
            width: 42,
            height: 42,
            decoration: BoxDecoration(
              color: iconColor.withOpacity(.10),
              borderRadius: BorderRadius.circular(13),
            ),
            child: Icon(
              icon,
              color: iconColor,
              size: 21,
            ),
          ),

          const SizedBox(width: 12),

          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  title,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 12.5,
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const SizedBox(height: 3),
                Text(
                  '$subtitle • $time',
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.dmSans(
                    color: Colors.white38,
                    fontSize: 10.5,
                  ),
                ),
              ],
            ),
          ),

          const SizedBox(width: 8),

          Text(
            status,
            style: GoogleFonts.dmSans(
              color: statusColor,
              fontSize: 11,
              fontWeight: FontWeight.w800,
            ),
          ),
        ],
      ),
    );
  }

  Widget _glassCard({
    required Widget child,
  }) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(
        horizontal: 16,
        vertical: 4,
      ),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(.32),
        borderRadius: BorderRadius.circular(22),
        border: Border.all(
          color: mint.withOpacity(.10),
        ),
      ),
      child: child,
    );
  }

  Widget _divider() {
    return Divider(
      height: 1,
      color: Colors.white.withOpacity(.06),
    );
  }
}
