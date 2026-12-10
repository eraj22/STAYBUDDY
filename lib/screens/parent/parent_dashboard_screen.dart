import 'dart:async';
import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:url_launcher/url_launcher.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/parent/parent_portal.dart';
import '../../widgets/responsive_shell.dart';
import '../../widgets/video_background.dart';
import '../../services/parent_push_notifications.dart';

import 'parent_child_details_screen.dart';
import 'parent_fees_screen.dart';
import 'parent_attendance_screen.dart';
import 'parent_location_screen.dart';
import '../chatbot_screen.dart';
import 'parent_warden_chat_screen.dart';
import 'parent_child_chat_screen.dart';
import 'parent_announcements_screen.dart';
import 'parent_emergency_screen.dart';
import 'parent_notifications_screen.dart';
import 'parent_profile_screen.dart';
import 'package:shared_preferences/shared_preferences.dart';
import '../parent_features/parent_child_switcher.dart';
import '../parent_features/parent_meetings_screen.dart';

class ParentDashboardScreen extends StatefulWidget {
  const ParentDashboardScreen({super.key});

  @override
  State<ParentDashboardScreen> createState() => _ParentDashboardScreenState();
}

class _ParentDashboardScreenState extends State<ParentDashboardScreen> with WidgetsBindingObserver {
  // Round 22: the IN/OUT card refreshes every 30 s and when the app comes back
  // to the front, so a new gate scan shows up without reopening the app.
  Timer? _statusRefresh;

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) _loadLinkedChild();
  }

  @override
  void dispose() {
    _statusRefresh?.cancel();
    WidgetsBinding.instance.removeObserver(this);
    super.dispose();
  }

  final GlobalKey<NavigatorState> _parentNavigatorKey =
      GlobalKey<NavigatorState>();

  static const Color background = AppTheme.tealDeep;
  static const Color darkTeal = AppTheme.tealDark;
  static const Color teal = AppTheme.teal;
  static const Color mint = AppTheme.tealMint;
  static const Color green = Color(0xFF35EE96);
  static const Color red = Color(0xFFFF6B6B);

  Map<String, dynamic> _child = const {};
  Map<String, dynamic> _booking = const {};
  Map<String, dynamic>? _todayAttendance;
  // P-1: all linked children (selected first). P-6: real fee-due reminder.
  List<Map<String, dynamic>> _children = const [];
  Map<String, dynamic>? _feeReminder;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _loadLinkedChild();
    _loadUnread();
    _statusRefresh = Timer.periodic(const Duration(seconds: 30), (_) {
      _loadLinkedChild();
      _loadUnread();
    });
    ParentPushNotifications.instance.initialize().catchError((_) {});
  }

  /// Unread count across every notification type, shown on the bell.
  int _unread = 0;

  Future<void> _loadUnread() async {
    try {
      final rows = await Api().getNotifications();
      final count = rows.whereType<Map>().where((r) => r['read_at'] == null).length;
      if (mounted) setState(() => _unread = count);
    } catch (_) {}
  }

  Future<void> _loadLinkedChild() async {
    try {
      final children = await Api().getParentChildren();
      if (mounted) {
        setState(() => _children = children.whereType<Map>().map((c) => Map<String, dynamic>.from(c)).toList());
      }
      if (children.isEmpty) {
        return;
      }

      final firstChild = Map<String, dynamic>.from(children.first as Map);
      final studentId = int.tryParse(firstChild['id']?.toString() ?? '');
      Map<String, dynamic> child = firstChild;
      Map<String, dynamic> booking = const {};
      Map<String, dynamic>? attendance;
      if (studentId != null) {
        final overview = await Api().getParentChildOverview(studentId);
        final student = overview['student'];
        if (student is Map) child = Map<String, dynamic>.from(student);
        final bookings = overview['bookings'];
        final attendanceData = overview['today_attendance'];
        attendance = attendanceData is Map
            ? Map<String, dynamic>.from(attendanceData)
            : null;
        if (bookings is List && bookings.isNotEmpty) {
          final preferred = bookings.cast<dynamic>().firstWhere(
            (item) => item is Map && item['status'] == 'confirmed',
            orElse: () => bookings.first,
          );
          if (preferred is Map) booking = Map<String, dynamic>.from(preferred);
        }
      }

      if (mounted) {
        setState(() {
          _child = child;
          _booking = booking;
          _todayAttendance = attendance;
        });
      }
      if (studentId != null) _loadFeeReminder(studentId);
    } catch (_) {
      // The screen stays usable; it simply shows no linked child until the
      // backend is available again.
    }
  }

  Future<void> _loadFeeReminder(int studentId) async {
    try {
      final reminders = await Api().parentFeeReminders();
      final mine = reminders.where((r) => r['student_user_id']?.toString() == '$studentId').toList();
      Map<String, dynamic>? reminder = mine.isEmpty ? null : mine.first;
      if (reminder != null) {
        final prefs = await SharedPreferences.getInstance();
        final snoozedUntil = DateTime.tryParse(prefs.getString('fee_reminder_snooze_${reminder['invoice_id']}') ?? '');
        if (snoozedUntil != null && snoozedUntil.isAfter(DateTime.now())) reminder = null;
      }
      if (mounted) setState(() => _feeReminder = reminder);
    } catch (_) {
      if (mounted) setState(() => _feeReminder = null);
    }
  }

  Future<void> _snoozeFeeReminder() async {
    final id = _feeReminder?['invoice_id'];
    if (id == null) return;
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString('fee_reminder_snooze_$id', DateTime.now().add(const Duration(days: 1)).toIso8601String());
    if (!mounted) return;
    setState(() => _feeReminder = null);
    ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('We will remind you again tomorrow.')));
  }

  Future<void> _switchChild(int id) async {
    await Api().selectParentChild(id);
    await _loadLinkedChild();
  }

  String get _childName => _child['name']?.toString() ?? 'No linked resident';
  String get _programme =>
      _child['department']?.toString().trim().isNotEmpty == true
      ? _child['department'].toString()
      : 'Resident profile';
  String get _university =>
      _child['university']?.toString().trim().isNotEmpty == true
      ? _child['university'].toString()
      : _booking['hostel_name']?.toString() ?? 'Hostel details unavailable';
  String get _roomLabel => _booking['room_number'] == null
      ? 'Room not assigned'
      : 'Room ${_booking['room_number']}';
  String get _bedLabel => _booking['bed_number'] == null
      ? 'Bed not assigned'
      : 'Bed ${_booking['bed_number']}';
  String get _attendanceDirection =>
      _todayAttendance?['direction']?.toString().toLowerCase() ?? '';
  bool get _hasAttendanceScan => _attendanceDirection == 'in' || _attendanceDirection == 'out';
  bool get _isInsideHostel => _attendanceDirection == 'in';

  /// Screens the assistant's "open" buttons can lead to from the parent portal.
  Widget? _parentScreenFor(String? target) => switch (target) {
        'parent_location' => const ParentLocationScreen(),
        'parent_attendance' => const ParentAttendanceScreen(),
        'parent_fees' => const ParentFeesScreen(),
        'parent_child_details' => const ParentChildDetailsScreen(),
        'parent_announcements' => const ParentAnnouncementsScreen(),
        'parent_emergency' => const ParentEmergencyScreen(),
        'parent_chat_warden' => const ParentWardenChatScreen(),
        'parent_chat_child' => const ParentChildChatScreen(),
        'parent_notifications' => const ParentNotificationsScreen(),
        'parent_profile' => const ParentProfileScreen(),
        'parent_meetings' => const ParentMeetingsScreen(),
        _ => null,
      };

  /// Markdown-free text for the voice panel and text-to-speech.
  String _plainAnswer(String text) => text
      .replaceAll('**', '')
      .replaceAll(RegExp(r'^\s*[-*•]\s+', multiLine: true), '')
      .replaceAll(RegExp(r'\n{3,}'), '\n\n')
      .trim();

  void _openScreen(Widget screen) {
    _parentNavigatorKey.currentState?.push(
      MaterialPageRoute(builder: (_) => screen),
    );
  }

  // The chat screen has its own Child / Warden switch, so the Chat tile opens
  // it directly instead of asking first.
  Future<void> _openChatChooser() async => _openScreen(const ParentChildChatScreen());

  // ignore: unused_element
  Future<void> _openChatChooserSheet() async {
    await showModalBottomSheet<void>(
      context: context,
      backgroundColor: Colors.transparent,
      isScrollControlled: true,
      builder: (sheetContext) => SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 520),
            child: Container(
              margin: const EdgeInsets.all(14),
              padding: const EdgeInsets.fromLTRB(20, 12, 20, 20),
              decoration: BoxDecoration(
                gradient: const LinearGradient(
                  begin: Alignment.topLeft,
                  end: Alignment.bottomRight,
                  colors: [Color(0xFF075D59), Color(0xFF063B3D)],
                ),
                borderRadius: BorderRadius.circular(26),
                border: Border.all(color: mint.withOpacity(.28)),
                boxShadow: [
                  BoxShadow(
                    color: Colors.black.withOpacity(.30),
                    blurRadius: 28,
                    offset: const Offset(0, 10),
                  ),
                ],
              ),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Center(
                    child: Container(
                      width: 42,
                      height: 4,
                      decoration: BoxDecoration(
                        color: Colors.white38,
                        borderRadius: BorderRadius.circular(4),
                      ),
                    ),
                  ),
                  const SizedBox(height: 18),
                  Text(
                    'Start a chat',
                    style: GoogleFonts.dmSans(
                      color: Colors.white,
                      fontSize: 20,
                      fontWeight: FontWeight.w800,
                    ),
                  ),
                  const SizedBox(height: 5),
                  Text(
                    'Choose who you would like to contact.',
                    style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 12),
                  ),
                  const SizedBox(height: 17),
                  _chatContactTile(
                    sheetContext,
                    icon: Icons.person_rounded,
                    title: _childName,
                    subtitle: 'Private chat with your child',
                    onTap: () => _openScreen(const ParentChildChatScreen()),
                  ),
                  const SizedBox(height: 10),
                  _chatContactTile(
                    sheetContext,
                    icon: Icons.support_agent_rounded,
                    title: 'Hostel warden',
                    subtitle: 'Contact the hostel team',
                    onTap: () => _openScreen(const ParentWardenChatScreen()),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _chatContactTile(
    BuildContext sheetContext, {
    required IconData icon,
    required String title,
    required String subtitle,
    required VoidCallback onTap,
  }) => Material(
        color: Colors.white.withOpacity(.055),
        borderRadius: BorderRadius.circular(17),
        child: InkWell(
          onTap: () {
            Navigator.pop(sheetContext);
            onTap();
          },
          borderRadius: BorderRadius.circular(17),
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 13, vertical: 12),
            child: Row(children: [
              Container(
                width: 44,
                height: 44,
                decoration: BoxDecoration(
                  color: mint.withOpacity(.15),
                  borderRadius: BorderRadius.circular(14),
                ),
                child: Icon(icon, color: mint, size: 22),
              ),
              const SizedBox(width: 12),
              Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text(title, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13, fontWeight: FontWeight.w800)),
                const SizedBox(height: 3),
                Text(subtitle, style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 11)),
              ])),
              const Icon(Icons.arrow_forward_ios_rounded, color: mint, size: 15),
            ]),
          ),
        ),
      );

  @override
  Widget build(BuildContext context) {
    return ParentPortal(
      navigatorKey: _parentNavigatorKey,
      builder: (_) => _buildDashboard(),
    );
  }

  Widget _buildDashboard() {
    return Scaffold(
      backgroundColor: Colors.transparent,
      body: VideoBackground(
        assetPath: 'assets/images/background.mp4',
        overlayOpacity: .18,
        child: Stack(
          children: [
            SafeArea(
              child: LayoutBuilder(
                builder: (context, constraints) {
                  return SingleChildScrollView(
                    physics: const BouncingScrollPhysics(),
                    padding: const EdgeInsets.fromLTRB(22, 18, 22, 124),
                    child: Center(
                        child: ConstrainedBox(
                        constraints: BoxConstraints(
                          maxWidth: ResponsiveShell.isWebPreview(context)
                              ? 1120
                              : 600,
                        ),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            _buildTopBar(),

                            const SizedBox(height: 26),

                            if (_children.length > 1) ...[
                              ChildSwitcher(
                                children: _children,
                                selectedId: int.tryParse('${_children.first['id']}'),
                                onChanged: _switchChild,
                                dark: true,
                              ),
                              const SizedBox(height: 14),
                            ],

                            _buildChildCard(),

                            if (_feeReminder != null) ...[
                              const SizedBox(height: 16),
                              _buildFeeReminder(),
                            ],

                            const SizedBox(height: 30),

                            _sectionTitle(
                              'Guardian Services',
                              'Stay connected to your child’s hostel life',
                              actions: [
                                // Round 22: voice assistant removed from the
                                // guardian portal; the chatbot stays.
                                _dashboardAction(
                                  icon: Icons.smart_toy_outlined,
                                  tooltip: 'Ask about your child',
                                  onTap: () =>
                                      _openScreen(const ChatbotScreen()),
                                ),
                              ],
                            ),

                            const SizedBox(height: 14),

                            _buildServicesGrid(),
                          ],
                        ),
                      ),
                    ),
                  );
                },
              ),
            ),
            _buildBottomNavigation(),
          ],
        ),
      ),
    );
  }

  // =========================================================
  // TOP BAR
  // =========================================================

  Widget _buildTopBar() {
    return SizedBox(
      height: 48,
      width: double.infinity,
      child: Stack(
        alignment: Alignment.center,
        children: [
          Align(
            alignment: Alignment.centerLeft,
            child: Container(
              width: 48,
              height: 48,
              clipBehavior: Clip.antiAlias,
              decoration: BoxDecoration(
                color: Colors.white,
                borderRadius: BorderRadius.circular(14),
                border: Border.all(color: mint.withOpacity(.75)),
                boxShadow: [
                  BoxShadow(
                    color: Colors.black.withOpacity(.18),
                    blurRadius: 10,
                    offset: const Offset(0, 4),
                  ),
                ],
              ),
              child: Transform.scale(
                scale: .82,
                child: Image.asset(
                  'assets/images/logo.png',
                  fit: BoxFit.contain,
                  semanticLabel: 'StayBuddy logo',
                ),
              ),
            ),
          ),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
            decoration: BoxDecoration(
              color: Colors.black.withOpacity(.28),
              borderRadius: BorderRadius.circular(22),
              border: Border.all(color: Colors.white.withOpacity(.18)),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Icon(
                  Icons.verified_user_rounded,
                  size: 14,
                  color: mint,
                ),
                const SizedBox(width: 6),
                Text(
                  'Guardian Portal',
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 11,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ],
            ),
          ),
          Align(
            alignment: Alignment.centerRight,
            child: _circleButton(
              icon: Icons.person_outline_rounded,
              onTap: () => _openScreen(const ParentProfileScreen()),
            ),
          ),
        ],
      ),
    );
  }

  Widget _dashboardAction({
    required IconData icon,
    required String tooltip,
    required VoidCallback onTap,
  }) {
    return Tooltip(
      message: tooltip,
      child: Material(
        color: Colors.transparent,
        child: InkWell(
          onTap: onTap,
          borderRadius: BorderRadius.circular(18),
          child: Container(
            width: 37,
            height: 37,
            decoration: BoxDecoration(
              color: teal.withOpacity(.26),
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: mint.withOpacity(.30)),
            ),
            child: Icon(icon, color: mint, size: 20),
          ),
        ),
      ),
    );
  }

  Widget _circleButton({required IconData icon, required VoidCallback onTap}) {
    return Material(
      color: Colors.transparent,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(50),
        child: Container(
          width: 44,
          height: 44,
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            color: Colors.black.withOpacity(.26),
            border: Border.all(color: Colors.white.withOpacity(.16)),
          ),
          child: Icon(icon, color: Colors.white, size: 22),
        ),
      ),
    );
  }

  // =========================================================
  // CHILD CARD
  // =========================================================

  Widget _buildChildCard() {
    final scanAt = DateTime.tryParse('${_todayAttendance?['occurred_at'] ?? ''}')?.toLocal();
    String since = '';
    if (scanAt != null) {
      final now = DateTime.now();
      final h = scanAt.hour % 12 == 0 ? 12 : scanAt.hour % 12;
      final time = '$h:${scanAt.minute.toString().padLeft(2, '0')} ${scanAt.hour >= 12 ? 'PM' : 'AM'}';
      final sameDay = scanAt.year == now.year && scanAt.month == now.month && scanAt.day == now.day;
      since = sameDay ? ' since $time' : ' since ${scanAt.day}/${scanAt.month} $time';
    }
    final attendanceLabel = !_hasAttendanceScan
        ? 'No attendance scan yet'
        : _isInsideHostel
        ? 'Currently inside hostel$since'
        : 'Currently outside hostel$since';
    final attendanceBadge = !_hasAttendanceScan
        ? 'NO SCAN'
        : _isInsideHostel
        ? 'IN'
        : 'OUT';
    final attendanceColor = !_hasAttendanceScan
        ? Colors.white70
        : _isInsideHostel
        ? green
        : Colors.orangeAccent;
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(20),
      decoration: BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [
            const Color(0xFF00645E).withOpacity(.95),
            const Color(0xFF003C3C).withOpacity(.95),
          ],
        ),
        borderRadius: BorderRadius.circular(28),
        border: Border.all(color: mint.withOpacity(.22)),
        boxShadow: [
          BoxShadow(
            color: teal.withOpacity(.12),
            blurRadius: 26,
            spreadRadius: 2,
          ),
        ],
      ),
      child: Column(
        children: [
          Row(
            crossAxisAlignment: CrossAxisAlignment.center,
            children: [
              Container(
                width: 74,
                height: 74,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  color: Colors.white.withOpacity(.10),
                  border: Border.all(color: mint, width: 1.5),
                ),
                child: const Icon(
                  Icons.person_rounded,
                  color: Colors.white,
                  size: 45,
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
                        fontSize: 22,
                        fontWeight: FontWeight.w800,
                      ),
                    ),

                    const SizedBox(height: 4),

                    Text(
                      _programme,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: Colors.white70,
                        fontSize: 12,
                      ),
                    ),

                    const SizedBox(height: 3),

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

                    const SizedBox(height: 8),

                    Wrap(
                      spacing: 8,
                      runSpacing: 8,
                      children: [
                        _smallInfoChip(Icons.meeting_room_outlined, _roomLabel),
                        _smallInfoChip(Icons.bed_outlined, _bedLabel),
                      ],
                    ),
                  ],
                ),
              ),
            ],
          ),

          const SizedBox(height: 18),

          Container(
            width: double.infinity,
            padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 11),
            decoration: BoxDecoration(
              color: Colors.black.withOpacity(.12),
              borderRadius: BorderRadius.circular(16),
            ),
            child: Row(
              children: [
                Container(
                  width: 9,
                  height: 9,
                  decoration: BoxDecoration(
                    color: attendanceColor,
                    shape: BoxShape.circle,
                  ),
                ),

                const SizedBox(width: 8),

                Expanded(
                  child: Text(
                    attendanceLabel,
                    overflow: TextOverflow.ellipsis,
                    style: GoogleFonts.dmSans(
                      color: Colors.white,
                      fontWeight: FontWeight.w600,
                      fontSize: 12,
                    ),
                  ),
                ),

                Text(
                  attendanceBadge,
                  style: GoogleFonts.dmSans(
                    color: attendanceColor,
                    fontWeight: FontWeight.w800,
                    fontSize: 12,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _smallInfoChip(IconData icon, String text) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 7),
      decoration: BoxDecoration(
        color: Colors.white.withOpacity(.07),
        borderRadius: BorderRadius.circular(12),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, color: mint, size: 15),
          const SizedBox(width: 5),
          Text(
            text,
            style: GoogleFonts.dmSans(
              color: Colors.white70,
              fontSize: 11,
              fontWeight: FontWeight.w600,
            ),
          ),
        ],
      ),
    );
  }

  // =========================================================
  // SECTION TITLE
  // =========================================================

  Widget _sectionTitle(String title, String subtitle, {List<Widget> actions = const []}) {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.center,
      children: [
        Expanded(
          child: Column(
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
              if (subtitle.isNotEmpty) ...[
                const SizedBox(height: 2),
                Text(
                  subtitle,
                  style: GoogleFonts.dmSans(color: Colors.white38, fontSize: 11),
                ),
              ],
            ],
          ),
        ),
        if (actions.isNotEmpty) ...actions,
      ],
    );
  }

  // =========================================================
  // SERVICES GRID
  // =========================================================

  Widget _buildServicesGrid() {
    final services = [
      _ParentService(
        title: 'Child Details',
        subtitle: 'Profile and accommodation',
        icon: Icons.badge_outlined,
        onTap: () {
          _openScreen(const ParentChildDetailsScreen());
        },
      ),

      _ParentService(
        title: 'Rent',
        subtitle: 'Bills and payment history',
        icon: Icons.account_balance_wallet_outlined,
        onTap: () {
          _openScreen(const ParentFeesScreen());
        },
      ),

      _ParentService(
        title: 'Attendance',
        subtitle: 'Entry and exit records',
        icon: Icons.fact_check_outlined,
        onTap: () {
          _openScreen(const ParentAttendanceScreen());
        },
      ),

      _ParentService(
        title: 'Live Location',
        subtitle: 'See the shared location',
        icon: Icons.location_on_outlined,
        onTap: () {
          _openScreen(const ParentLocationScreen());
        },
      ),

      _ParentService(
        title: 'Chat',
        subtitle: 'Message your child or warden',
        icon: Icons.forum_rounded,
        onTap: _openChatChooser,
      ),

      _ParentService(
        title: 'Hostel Notices',
        subtitle: 'Updates from the hostel',
        icon: Icons.campaign_outlined,
        onTap: () {
          _openScreen(const ParentAnnouncementsScreen());
        },
      ),

      _ParentService(
        title: 'Emergency Alerts',
        subtitle: 'Contact the warden quickly',
        icon: Icons.emergency_outlined,
        danger: true,
        onTap: () {
          _openScreen(const ParentEmergencyScreen());
        },
      ),
    ];

    return LayoutBuilder(
      builder: (context, constraints) {
        final isWeb = ResponsiveShell.isWebPreview(context);
        final bool narrow = constraints.maxWidth < 370;

        return GridView.builder(
          shrinkWrap: true,
          physics: const NeverScrollableScrollPhysics(),
          itemCount: services.length,
          gridDelegate: SliverGridDelegateWithFixedCrossAxisCount(
            crossAxisCount: isWeb ? 4 : (narrow ? 1 : 2),
            crossAxisSpacing: 15,
            mainAxisSpacing: 15,
            // Give every card enough vertical room for two-line labels on
            // compact phone widths. This prevents a RenderFlex overflow.
            childAspectRatio: isWeb ? 1.85 : (narrow ? 3.25 : 1.55),
          ),
          itemBuilder: (_, index) {
            return _serviceCard(services[index]);
          },
        );
      },
    );
  }

  Widget _serviceCard(_ParentService service) {
    final Color iconColor = service.danger ? Colors.redAccent : mint;

    final Color cardBorder = service.danger
        ? Colors.redAccent.withOpacity(.30)
        : mint.withOpacity(.13);

    return Material(
      color: Colors.transparent,
      child: InkWell(
        onTap: service.onTap,
        borderRadius: BorderRadius.circular(22),
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 13),
          decoration: BoxDecoration(
            gradient: LinearGradient(
              begin: Alignment.topLeft,
              end: Alignment.bottomRight,
              colors: service.danger
                  ? [
                      const Color(0xFF40282B).withOpacity(.94),
                      const Color(0xFF073F41).withOpacity(.96),
                    ]
                  : [
                      const Color(0xFF07585A).withOpacity(.94),
                      const Color(0xFF033D40).withOpacity(.96),
                    ],
            ),
            borderRadius: BorderRadius.circular(22),
            border: Border.all(color: cardBorder),
            boxShadow: [
              BoxShadow(
                color: Colors.black.withOpacity(.24),
                blurRadius: 16,
                offset: const Offset(0, 7),
              ),
            ],
          ),
          child: Row(
            children: [
              Container(
                width: 46,
                height: 46,
                decoration: BoxDecoration(
                  gradient: LinearGradient(
                    colors: service.danger
                        ? [Colors.redAccent.withOpacity(.20), Colors.redAccent.withOpacity(.08)]
                        : [mint.withOpacity(.22), mint.withOpacity(.08)],
                  ),
                  borderRadius: BorderRadius.circular(15),
                ),
                child: Icon(service.icon, color: iconColor, size: 23),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      service.title,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: service.danger ? const Color(0xFFFF9A9A) : Colors.white,
                        fontSize: 13,
                        fontWeight: FontWeight.w800,
                      ),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      service.subtitle,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: Colors.white70,
                        fontSize: 10,
                        height: 1.3,
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(width: 6),
              Icon(Icons.arrow_forward_ios_rounded, color: iconColor.withOpacity(.8), size: 13),
            ],
          ),
        ),
      ),
    );
  }

  // =========================================================
  // IMPORTANT CARDS
  // =========================================================

  Widget _buildFeeReminder() {
    final r = _feeReminder!;
    final days = int.tryParse('${r['days_until_due']}') ?? 0;
    final amount = double.tryParse('${r['remaining_amount']}')?.round() ?? 0;
    final when = days < 0 ? 'was due ${-days} day${days == -1 ? '' : 's'} ago' : days == 0 ? 'is due today' : 'is due in $days day${days == 1 ? '' : 's'}';
    final overdue = days < 0;
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(15),
      decoration: BoxDecoration(
        color: Colors.white.withOpacity(.08),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: (overdue ? red : mint).withOpacity(.45)),
      ),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Row(children: [
          Icon(Icons.receipt_long_rounded, color: overdue ? red : mint),
          const SizedBox(width: 10),
          Expanded(
            child: Text(overdue ? 'Rent overdue' : 'Fee due reminder',
                style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 16)),
          ),
        ]),
        const SizedBox(height: 6),
        Text(
          '${r['title'] ?? 'Hostel fee'} for ${r['student_name'] ?? _childName}: PKR $amount $when (${r['hostel_name'] ?? ''}).',
          style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 13, height: 1.4),
        ),
        const SizedBox(height: 8),
        Row(children: [
          TextButton(
            onPressed: _snoozeFeeReminder,
            style: TextButton.styleFrom(foregroundColor: Colors.white70),
            child: const Text('Remind me later'),
          ),
          const Spacer(),
          FilledButton(
            onPressed: () => _openScreen(const ParentFeesScreen()),
            style: FilledButton.styleFrom(backgroundColor: overdue ? red : teal),
            child: const Text('View rent'),
          ),
        ]),
      ]),
    );
  }

  Widget _buildAttendanceUpdate() {
    return _infoCard(
      icon: Icons.login_rounded,
      iconColor: green,
      title: '$_childName hostel update',
      description: 'Today at 7:45 AM',
      trailing: 'IN',
      trailingColor: green,
      onTap: () {
        _openScreen(const ParentAttendanceScreen());
      },
    );
  }

  Widget _buildAnnouncement() {
    return _infoCard(
      icon: Icons.campaign_outlined,
      iconColor: const Color(0xFFFFD166),
      title: 'Hostel Announcement',
      description: 'Mess timing has been updated.',
      trailing: 'Read',
      onTap: () {
        _openScreen(const ParentAnnouncementsScreen());
      },
    );
  }

  Widget _infoCard({
    required IconData icon,
    required Color iconColor,
    required String title,
    required String description,
    required String trailing,
    required VoidCallback onTap,
    Color trailingColor = mint,
  }) {
    return Material(
      color: Colors.transparent,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(20),
        child: Container(
          width: double.infinity,
          padding: const EdgeInsets.all(15),
          decoration: BoxDecoration(
            color: Colors.black.withOpacity(.32),
            borderRadius: BorderRadius.circular(20),
            border: Border.all(color: Colors.white.withOpacity(.08)),
          ),
          child: Row(
            children: [
              Container(
                width: 45,
                height: 45,
                decoration: BoxDecoration(
                  color: iconColor.withOpacity(.12),
                  borderRadius: BorderRadius.circular(14),
                ),
                child: Icon(icon, color: iconColor, size: 22),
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
                      description,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: Colors.white.withOpacity(0.45),
                        fontSize: 11,
                        height: 1.3,
                      ),
                    ),
                  ],
                ),
              ),

              const SizedBox(width: 8),

              Text(
                trailing,
                style: GoogleFonts.dmSans(
                  color: trailingColor,
                  fontSize: 11,
                  fontWeight: FontWeight.w700,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  // =========================================================
  // BOTTOM NAVIGATION
  // =========================================================

  Widget _buildBottomNavigation() {
    return Positioned(
      left: 16,
      right: 16,
      bottom: 14,
      child: SafeArea(
        top: false,
        // Round 18: centred and narrower, matching the centred layout.
        child: Center(
        child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 440),
        child: Container(
          height: 68,
          padding: const EdgeInsets.symmetric(horizontal: 12),
          decoration: BoxDecoration(
            color: Colors.black.withOpacity(.72),
            borderRadius: BorderRadius.circular(24),
            border: Border.all(color: Colors.white.withOpacity(.18)),
            boxShadow: [
              BoxShadow(
                color: Colors.black.withOpacity(.35),
                blurRadius: 18,
                offset: const Offset(0, 8),
              ),
            ],
          ),
          child: Row(
            children: [
              _navItem(
                icon: Icons.home_rounded,
                label: 'Home',
                active: true,
                onTap: () {},
              ),

              _navItem(
                icon: _unread > 0 ? Icons.notifications_active_rounded : Icons.notifications_none_rounded,
                label: _unread > 0 ? 'Notifications ($_unread)' : 'Notifications',
                active: _unread > 0,
                onTap: () {
                  _openScreen(const ParentNotificationsScreen());
                  Future.delayed(const Duration(seconds: 2), _loadUnread);
                },
              ),

              _navItem(
                icon: Icons.person_outline_rounded,
                label: 'Profile',
                onTap: () {
                  _openScreen(const ParentProfileScreen());
                },
              ),
            ],
          ),
        ),
        ),
        ),
      ),
    );
  }

  Widget _navItem({
    required IconData icon,
    required String label,
    required VoidCallback onTap,
    bool active = false,
  }) {
    return Expanded(
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(18),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Icon(icon, size: 21, color: active ? mint : Colors.white30),

            const SizedBox(height: 4),

            Text(
              label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: GoogleFonts.dmSans(
                color: active ? mint : Colors.white30,
                fontSize: 9,
                fontWeight: active ? FontWeight.w700 : FontWeight.w500,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _ParentService {
  final String title;
  final String subtitle;
  final IconData icon;
  final VoidCallback onTap;
  final bool danger;

  const _ParentService({
    required this.title,
    required this.subtitle,
    required this.icon,
    required this.onTap,
    this.danger = false,
  });
}
