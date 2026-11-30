import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:video_player/video_player.dart';
import '../../api.dart';

class ParentChildDetailsScreen extends StatefulWidget {
  const ParentChildDetailsScreen({super.key});

  @override
  State<ParentChildDetailsScreen> createState() =>
      _ParentChildDetailsScreenState();
}

class _ParentChildDetailsScreenState
    extends State<ParentChildDetailsScreen> {
  late VideoPlayerController _videoController;
  Map<String, dynamic> _student = const {};
  Map<String, dynamic> _booking = const {};
  Map<String, dynamic> _warden = const {};
  Map<String, dynamic>? _attendance;

  static const Color background = Color(0xFF063E40);
  static const Color darkTeal = Color(0xFF074F51);
  static const Color teal = Color(0xFF0A6B6E);
  static const Color mint = Color(0xFF5DCAA5);
  static const Color green = Color(0xFF35EE96);

  @override
  void initState() {
    super.initState();
    _loadChild();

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

  Future<void> _loadChild() async {
    try {
      final children = await Api().getParentChildren();
      if (children.isEmpty || children.first is! Map) return;
      final child = Map<String, dynamic>.from(children.first as Map);
      final id = int.tryParse(child['id']?.toString() ?? '');
      if (id == null) return;
      final overview = await Api().getParentChildOverview(id);
      final bookings = overview['bookings'] as List? ?? const [];
      final rows = bookings.whereType<Map>().toList();
      final booking = rows.firstWhere((row) => row['status']?.toString() == 'confirmed', orElse: () => rows.isEmpty ? const {} : rows.first);
      final wardens = overview['wardens'] as List? ?? const [];
      if (!mounted) return;
      setState(() { _student = overview['student'] is Map ? Map<String, dynamic>.from(overview['student'] as Map) : child; _booking = Map<String, dynamic>.from(booking); _warden = wardens.isNotEmpty && wardens.first is Map ? Map<String, dynamic>.from(wardens.first as Map) : const {}; _attendance = overview['today_attendance'] is Map ? Map<String, dynamic>.from(overview['today_attendance'] as Map) : null; });
    } catch (_) {}
  }

  String get _name => _student['name']?.toString() ?? 'No linked student';
  String get _university => _student['university']?.toString().trim().isNotEmpty == true ? _student['university'].toString() : 'Not provided';
  String get _department => _student['department']?.toString().trim().isNotEmpty == true ? _student['department'].toString() : 'Not provided';
  String get _semester => _booking['student_semester']?.toString().trim().isNotEmpty == true ? _booking['student_semester'].toString() : 'Not provided';
  bool get _inside => _attendance?['direction']?.toString().toLowerCase() == 'in';
  String get _attendanceLabel => _attendance == null ? 'No attendance scan today' : _inside ? 'Currently inside hostel' : 'Currently outside hostel';

  @override
  void dispose() {
    _videoController.dispose();
    super.dispose();
  }

  void _showComingSoon(String title) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('$title will be connected next.'),
        backgroundColor: darkTeal,
        behavior: SnackBarBehavior.floating,
      ),
    );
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
                          crossAxisAlignment:
                              CrossAxisAlignment.start,
                          children: [
                            _buildProfileCard(),

                            const SizedBox(height: 20),

                            _sectionTitle(
                              'Hostel Details',
                              'Current room and accommodation information',
                            ),

                            const SizedBox(height: 12),

                            _buildHostelDetailsCard(),

                            const SizedBox(height: 20),

                            _sectionTitle(
                              'Academic Details',
                              'University and course information',
                            ),

                            const SizedBox(height: 12),

                            _buildAcademicCard(),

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
              'Child Details',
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
                color: mint.withOpacity(.12),
              ),
            ),
            child: const Icon(
              Icons.person_outline_rounded,
              color: mint,
              size: 21,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildProfileCard() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(20),
      decoration: BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [
            const Color(0xFF00645E).withOpacity(.95),
            const Color(0xFF003A3A).withOpacity(.96),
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
            crossAxisAlignment: CrossAxisAlignment.center,
            children: [
              Container(
                width: 76,
                height: 76,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  color: Colors.white.withOpacity(.10),
                  border: Border.all(
                    color: mint,
                    width: 1.5,
                  ),
                ),
                child: const Icon(
                  Icons.person_rounded,
                  color: Colors.white,
                  size: 47,
                ),
              ),

              const SizedBox(width: 14),

              Expanded(
                child: Column(
                  crossAxisAlignment:
                      CrossAxisAlignment.start,
                  children: [
                    Text(
                      _name,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: Colors.white,
                        fontSize: 21,
                        fontWeight: FontWeight.w800,
                      ),
                    ),

                    if (_department != 'Not provided') ...[
                      const SizedBox(height: 4),
                      Text(
                        _department,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: GoogleFonts.dmSans(
                          color: Colors.white70,
                          fontSize: 12,
                        ),
                      ),
                    ],
                    if (_university != 'Not provided') ...[
                      const SizedBox(height: 3),
                      Text(
                        _university,
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                        style: GoogleFonts.dmSans(
                          color: mint,
                          fontSize: 12,
                          height: 1.25,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ],
                  ],
                ),
              ),
            ],
          ),

          const SizedBox(height: 18),

          Container(
            width: double.infinity,
            padding: const EdgeInsets.symmetric(
              horizontal: 14,
              vertical: 11,
            ),
            decoration: BoxDecoration(
              color: Colors.black.withOpacity(.13),
              borderRadius: BorderRadius.circular(16),
            ),
            child: Row(
              children: [
                Container(
                  width: 9,
                  height: 9,
                  decoration: const BoxDecoration(
                    color: green,
                    shape: BoxShape.circle,
                  ),
                ),

                const SizedBox(width: 8),

                Expanded(
                  child: Text(
                    _attendanceLabel,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: GoogleFonts.dmSans(
                      color: Colors.white,
                      fontSize: 12,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),

                Text(
                  _attendance == null ? 'NO SCAN' : _inside ? 'IN' : 'OUT',
                  style: GoogleFonts.dmSans(
                    color: green,
                    fontSize: 12,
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

  Widget _buildHostelDetailsCard() {
    return _glassCard(
      child: Column(
        children: [
          _DetailRow(
            icon: Icons.apartment_rounded,
            label: 'Hostel',
            value: _booking['hostel_name']?.toString() ?? 'Not assigned',
          ),
          _DetailRow(
            icon: Icons.meeting_room_outlined,
            label: 'Room',
            value: _booking['room_number']?.toString() ?? 'Not assigned',
          ),
          _DetailRow(
            icon: Icons.bed_outlined,
            label: 'Bed',
            value: _booking['bed_number']?.toString() ?? 'Not assigned',
          ),
          _DetailRow(
            icon: Icons.layers_outlined,
            label: 'Floor',
            value: _booking['floor_label']?.toString() ?? 'Not provided',
          ),
          _DetailRow(
            icon: Icons.support_agent_outlined,
            label: 'Warden',
            value: _warden['name']?.toString() ?? 'Not assigned',
          ),
          _DetailRow(
            icon: Icons.phone_outlined,
            label: 'Warden contact',
            value: _warden['phone']?.toString() ?? 'Not provided',
            isLast: true,
          ),
        ],
      ),
    );
  }

  Widget _buildAcademicCard() {
    return _glassCard(
      child: Column(
        children: [
          _DetailRow(
            icon: Icons.school_outlined,
            label: 'University',
            value: _university,
          ),
          _DetailRow(
            icon: Icons.menu_book_rounded,
            label: 'Program',
            value: _department,
          ),
          _DetailRow(
            icon: Icons.calendar_month_outlined,
            label: 'Semester',
            value: _semester,
            isLast: true,
          ),
        ],
      ),
    );
  }

  Widget _buildQuickActions() {
    return Column(
      children: [
        Row(
          children: [
            Expanded(
              child: _actionButton(
                icon: Icons.location_on_outlined,
                title: 'Live Location',
                onTap: () =>
                    _showComingSoon('Live Location'),
              ),
            ),

            const SizedBox(width: 10),

            Expanded(
              child: _actionButton(
                icon: Icons.chat_bubble_outline_rounded,
                title: 'Chat',
                onTap: () =>
                    _showComingSoon('Child Chat'),
              ),
            ),
          ],
        ),

        const SizedBox(height: 10),

        SizedBox(
          width: double.infinity,
          child: _actionButton(
            icon: Icons.fact_check_outlined,
            title: 'View Attendance',
            onTap: () =>
                _showComingSoon('Attendance'),
          ),
        ),
      ],
    );
  }

  Widget _actionButton({
    required IconData icon,
    required String title,
    required VoidCallback onTap,
  }) {
    return Material(
      color: Colors.transparent,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(17),
        child: Container(
          padding: const EdgeInsets.symmetric(
            horizontal: 13,
            vertical: 15,
          ),
          decoration: BoxDecoration(
            color: Colors.black.withOpacity(.32),
            borderRadius: BorderRadius.circular(17),
            border: Border.all(
              color: mint.withOpacity(.18),
            ),
          ),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Icon(
                icon,
                color: mint,
                size: 19,
              ),
              const SizedBox(width: 7),
              Flexible(
                child: Text(
                  title,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  textAlign: TextAlign.center,
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 11.5,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
            ],
          ),
        ),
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
        vertical: 5,
      ),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(.32),
        borderRadius: BorderRadius.circular(22),
        border: Border.all(
          color: mint.withOpacity(.12),
        ),
      ),
      child: child,
    );
  }
}

class _DetailRow extends StatelessWidget {
  final IconData icon;
  final String label;
  final String value;
  final bool isLast;

  const _DetailRow({
    required this.icon,
    required this.label,
    required this.value,
    this.isLast = false,
  });

  @override
  Widget build(BuildContext context) {
    const mint = Color(0xFF85FFF2);

    return Container(
      padding: const EdgeInsets.symmetric(
        vertical: 14,
      ),
      decoration: BoxDecoration(
        border: isLast
            ? null
            : Border(
                bottom: BorderSide(
                  color: Colors.white.withOpacity(.07),
                ),
              ),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.center,
        children: [
          Container(
            width: 38,
            height: 38,
            decoration: BoxDecoration(
              color: mint.withOpacity(.07),
              borderRadius: BorderRadius.circular(12),
            ),
            child: Icon(
              icon,
              color: mint,
              size: 19,
            ),
          ),

          const SizedBox(width: 11),

          Expanded(
            flex: 4,
            child: Text(
              label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: GoogleFonts.dmSans(
                color: Colors.white54,
                fontSize: 11.5,
              ),
            ),
          ),

          const SizedBox(width: 8),

          Expanded(
            flex: 6,
            child: Text(
              value,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              textAlign: TextAlign.end,
              style: GoogleFonts.dmSans(
                color: Colors.white,
                fontSize: 11.5,
                height: 1.3,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
