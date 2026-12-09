import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:video_player/video_player.dart';
import '../../widgets/static_background.dart';
import '../../api.dart';
import '../../widgets/day_picker_bar.dart';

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
  DateTime _selectedDate = DateUtils.dateOnly(DateTime.now());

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
    ); // background video replaced by a static image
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
  String _time(Map<String, dynamic>? event) { final time = event == null ? null : _eventTime(event); if (time == null) return '—'; final hour = time.hour % 12 == 0 ? 12 : time.hour % 12; return '$hour:${time.minute.toString().padLeft(2, '0')} ${time.hour >= 12 ? 'PM' : 'AM'}'; }
  List<Map<String, dynamic>> get _todayEvents => _events.where((e) { final t = _eventTime(e); return t != null && DateUtils.isSameDay(t, _selectedDate); }).toList();
  bool get _selectedIsToday => DateUtils.isSameDay(_selectedDate, DateTime.now());
  Map<String, dynamic>? get _latestEvent => _events.isEmpty ? null : _events.first;
  String get _childName => _child['name']?.toString() ?? 'Linked resident';
  // Round 20: the header shows where the child stays instead of the university.
  String get _university {
    final room = _child['room_number']?.toString().trim() ?? '';
    if (room.isEmpty) return 'Room not assigned yet';
    final floor = _child['floor_label']?.toString().trim() ?? '';
    final bed = _child['bed_number']?.toString().trim() ?? '';
    return '${floor.isEmpty ? 'Floor —' : floor} · Room $room · Bed ${bed.isEmpty ? '—' : bed}';
  }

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
                          maxWidth: 900,
                        ),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            _buildCurrentStatusCard(),

                            const SizedBox(height: 20),

                            DayPickerBar(
                              date: _selectedDate,
                              caption: 'Daily attendance · Tap to choose a date',
                              helpText: 'Choose an attendance date',
                              onChanged: (d) => setState(() => _selectedDate = d),
                            ),

                            const SizedBox(height: 18),

                            _sectionTitle(
                              _selectedIsToday ? 'Today' : DayPickerBar.label(_selectedDate),
                              'Hostel entry and exit activity, newest first',
                            ),

                            const SizedBox(height: 12),

                            _buildTodayActivity(),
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
      return const Positioned.fill(child: AppStaticBackground());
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
                        fontSize: 12,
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
                          fontSize: 13,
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
                          fontSize: 11,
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
          _selectedIsToday ? 'No attendance scan has been recorded today.' : 'No attendance scan was recorded on this day.',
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
                    fontSize: 13,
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
                    fontSize: 11,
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
