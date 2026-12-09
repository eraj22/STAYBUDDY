import 'dart:async';
import 'notifications_inbox_screen.dart';
import 'dart:convert';
import 'package:flutter/material.dart';
import '../widgets/assistant_icon_button.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:image_picker/image_picker.dart';
import 'package:geolocator/geolocator.dart';

import '../api.dart';
import '../routes.dart';
import '../theme.dart';
import '../utils/currency.dart';
import '../widgets/responsive_shell.dart';
import '../widgets/cnic_upload.dart';
import '../widgets/video_background.dart';
import '../widgets/compact_date_picker.dart';
import '../widgets/chat_composer.dart';
import 'student_qr_attendance_screen.dart';
import 'student_announcements_screen.dart';
import 'student_location_sharing_screen.dart';
import 'student_mess_timetable_screen.dart';
import 'student_hostel_rent_screen.dart';
import 'student_penalties_screen.dart';
import 'student_bed_availability_screen.dart';
import 'student_chats_screen.dart';
import 'student_roommate_search_screen.dart';
import 'chatbot_screen.dart';
import 'student_features/student_search_screen.dart';
import 'student_features/leave_hostel_screen.dart';
import 'student_hostel_access_screen.dart';
import '../widgets/choose_room_sheet.dart';
import '../utils/validators.dart';
import 'hostel_dataset_discovery.dart';
import '../widgets/delete_account_dialog.dart';

/// Resident-only tools. This screen receives a confirmed assignment from the
/// access endpoint; every action is then checked again by the server.
class StudentHostelHubScreen extends StatefulWidget {
  const StudentHostelHubScreen({super.key, required this.assignment});

  final Map<String, dynamic> assignment;

  @override
  State<StudentHostelHubScreen> createState() => _StudentHostelHubScreenState();
}

class _StudentHostelHubScreenState extends State<StudentHostelHubScreen> {
  final GlobalKey<ScaffoldState> _portalScaffoldKey = GlobalKey<ScaffoldState>();
  bool _loading = true;
  String? _loadError;
  Map<String, dynamic> _profile = const {};
  Map<String, dynamic> _fees = const {};
  List<dynamic> _complaints = const [];
  List<dynamic> _attendanceItems = const [];

  // Round 19: the room is re-read from the server so a room change made by
  // the warden or owner shows up without signing out.
  Map<String, dynamic>? _liveAssignment;
  Timer? _assignmentTimer;
  Map<String, dynamic> get _assignment => _liveAssignment ?? widget.assignment;

  Future<void> _refreshAssignment() async {
    try {
      final access = await Api().getStudentAccess();
      final list = (access['assignments'] is List ? access['assignments'] as List : const []).whereType<Map>().map((m) => Map<String, dynamic>.from(m)).toList();
      if (list.isEmpty || !mounted) return;
      final current = list.firstWhere((m) => '${m['booking_id']}' == '${widget.assignment['booking_id']}', orElse: () => list.first);
      final old = _assignment;
      if ('${old['room_id']}|${old['bed_number']}|${old['room_number']}|${old['floor_label']}' !=
          '${current['room_id']}|${current['bed_number']}|${current['room_number']}|${current['floor_label']}' || _liveAssignment == null) {
        setState(() => _liveAssignment = current);
      }
    } catch (_) {}
  }

  @override
  void dispose() {
    _assignmentTimer?.cancel();
    super.dispose();
  }

  int get _hostelId => int.tryParse(_assignment['hostel_id'].toString()) ?? 0;
  String get _hostelName => _assignment['hostel_name']?.toString() ?? 'My Hostel';
  String get _studentName => _profile['name']?.toString().trim().isNotEmpty == true ? _profile['name'].toString() : 'Resident';

  @override
  void initState() {
    super.initState();
    _loadDashboard();
    _loadUnreadCount();
    _assignmentTimer = Timer.periodic(const Duration(seconds: 30), (_) => _refreshAssignment());
  }

  int _unreadNotifications = 0;

  Future<void> _loadUnreadCount() async {
    try {
      final rows = await Api().getNotifications();
      final count = rows.whereType<Map>().where((n) => n['read_at'] == null).length;
      if (mounted) setState(() => _unreadNotifications = count);
    } catch (_) {}
  }

  Future<T?> _safe<T>(Future<T> request) async { try { return await request; } catch (_) { return null; } }

  Future<void> _loadDashboard() async {
    if (mounted) setState(() { _loading = true; _loadError = null; });
    try {
      unawaited(_refreshAssignment());
      final data = await Future.wait([
        _safe(Api().getStudentProfile()), _safe(Api().getComplaints()),
        _safe(Api().getStudentAttendanceEvents(hostelId: _hostelId)),
        _safe(Api().getStudentFeeStatement()),
      ]);
      if (!mounted) return;
      setState(() {
        _profile = Map<String, dynamic>.from(data[0] as Map? ?? const {});
        _complaints = List<dynamic>.from(data[1] as List? ?? const []);
        _attendanceItems = List<dynamic>.from(data[2] as List? ?? const []);
        _fees = Map<String, dynamic>.from(data[3] as Map? ?? const {});
        _loading = false;
      });
    } catch (e) { if (mounted) setState(() { _loading = false; _loadError = e.toString().replaceFirst('Exception: ', ''); }); }
  }

  @override
  Widget build(BuildContext context) {
    return ResponsiveShell(
      child: Scaffold(
        backgroundColor: Colors.transparent,
        body: VideoBackground(
          assetPath: 'assets/images/background.mp4',
          overlayOpacity: .22,
          tintColor: AppTheme.tealDeep,
          tintOpacity: .12,
          cardMargin: const EdgeInsets.all(12),
          cardRadius: 30,
          cardColor: const Color(0x88003331),
          child: SafeArea(child: _loading ? const Center(child: CircularProgressIndicator(color: AppTheme.tealMint)) : _loadError != null ? _loadFailure() : _portal()),
        ),
      ),
    );
  }

  Widget _portal() => Scaffold(
    key: _portalScaffoldKey,
    backgroundColor: Colors.transparent,
    drawer: _studentDrawer(),
    body: RefreshIndicator(
      color: AppTheme.tealMint,
      onRefresh: _loadDashboard,
      child: Center(
        child: ConstrainedBox(
          constraints: BoxConstraints(
            maxWidth: ResponsiveShell.isWebPreview(context) ? 1120 : double.infinity,
          ),
          child: ListView(padding: const EdgeInsets.fromLTRB(26, 28, 26, 42), children: [
        SizedBox(
          height: 54,
          // Row (not Stack) so the portal badge shrinks instead of sitting
          // under the bell on phone widths.
          child: Row(children: [
            Align(
              alignment: Alignment.centerLeft,
              child: Container(
                width: 54, height: 54, padding: const EdgeInsets.all(8),
                decoration: BoxDecoration(color: Colors.white, borderRadius: BorderRadius.circular(16)),
                child: Image.asset('assets/images/logo.png', fit: BoxFit.contain, semanticLabel: 'StayBuddy logo'),
              ),
            ),
            const SizedBox(width: 8),
            Expanded(child: Center(child: FittedBox(fit: BoxFit.scaleDown, child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 13, vertical: 10),
                decoration: BoxDecoration(color: const Color(0x29000000), border: Border.all(color: const Color(0xFF367572)), borderRadius: BorderRadius.circular(23)),
                child: Row(mainAxisSize: MainAxisSize.min, children: [
                  const Icon(Icons.verified_user_rounded, color: AppTheme.tealMint, size: 16),
                  const SizedBox(width: 7),
                  Text('Resident Portal', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 12, fontWeight: FontWeight.w800)),
                ]),
              )))),
            const SizedBox(width: 8),
            Align(
              alignment: Alignment.centerRight,
              child: Row(mainAxisSize: MainAxisSize.min, children: [
                Tooltip(
                  message: 'Notifications',
                  child: InkWell(
                    onTap: () async {
                      await Navigator.push(context, MaterialPageRoute(builder: (_) => const NotificationsInboxScreen()));
                      _loadUnreadCount();
                    },
                    borderRadius: BorderRadius.circular(28),
                    child: Stack(clipBehavior: Clip.none, children: [
                      Container(width: 52, height: 52, decoration: BoxDecoration(shape: BoxShape.circle, color: const Color(0x29000000), border: Border.all(color: const Color(0xFF367572))), child: const Icon(Icons.notifications_rounded, color: Colors.white, size: 25)),
                      if (_unreadNotifications > 0)
                        Positioned(
                          right: -2, top: -2,
                          child: Container(
                            padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                            constraints: const BoxConstraints(minWidth: 20),
                            decoration: BoxDecoration(color: const Color(0xFFFF6B6B), borderRadius: BorderRadius.circular(10)),
                            child: Text(_unreadNotifications > 99 ? '99+' : '$_unreadNotifications', textAlign: TextAlign.center, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 10, fontWeight: FontWeight.w800)),
                          ),
                        ),
                    ]),
                  ),
                ),
                const SizedBox(width: 10),
                InkWell(
                  onTap: () => _portalScaffoldKey.currentState?.openDrawer(),
                  borderRadius: BorderRadius.circular(28),
                  child: Container(width: 52, height: 52, decoration: BoxDecoration(shape: BoxShape.circle, color: const Color(0x29000000), border: Border.all(color: const Color(0xFF367572))), child: const Icon(Icons.menu_rounded, color: Colors.white, size: 27)),
                ),
              ]),
            ),
          ]),
        ),
        const SizedBox(height: 16), Text(_greeting(), style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 13)),
        const SizedBox(height: 8),
        Row(children: [CircleAvatar(radius: 35, backgroundColor: AppTheme.teal, child: Text(_studentName.substring(0, 1).toUpperCase(), style: GoogleFonts.dmSans(color: Colors.white, fontSize: 32, fontWeight: FontWeight.w700))), const SizedBox(width: 13), Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [Text(_studentName, maxLines: 2, overflow: TextOverflow.visible, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 32, fontWeight: FontWeight.w700)), Text('Here is your stay at $_hostelName', maxLines: 2, overflow: TextOverflow.visible, style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 12))]))]),
        if (_needsRoom) ...[const SizedBox(height: 24), _chooseRoomCard()],
        const SizedBox(height: 31), _residentStatusAndEmergency(),
        const SizedBox(height: 30), _section('Today at your hostel', 'Your live resident overview'), const SizedBox(height: 15), _liveStats(),
        const SizedBox(height: 30), Row(children: [Expanded(child: _section('Quick access', 'Open the hostel tools you use most')), const AssistantIconButton(tooltip: 'Ask about your stay')]), const SizedBox(height: 14), _quickAccess(),
          ]),
        ),
      ),
    ),
  );

  /// Joined with the hostel password but no bed chosen yet.
  bool get _needsRoom => _assignment['room_id'] == null && !_roomChosen;
  bool _roomChosen = false;

  Future<void> _chooseRoom() async {
    final bookingId = int.tryParse('${_assignment['booking_id']}');
    if (bookingId == null) return;
    final done = await showChooseRoomSheet(context, bookingId: bookingId, hostelId: _hostelId);
    if (!done || !mounted) return;
    setState(() => _roomChosen = true);
    ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Your room and bed are confirmed.')));
    Navigator.of(context).pushAndRemoveUntil(
      MaterialPageRoute(builder: (_) => const StudentHostelAccessScreen(openHubImmediately: true)),
      (_) => false,
    );
  }

  Widget _chooseRoomCard() => Material(
        color: Colors.transparent,
        child: InkWell(
          onTap: _chooseRoom,
          borderRadius: BorderRadius.circular(20),
          child: Container(
            padding: const EdgeInsets.all(18),
            decoration: BoxDecoration(
              gradient: const LinearGradient(colors: [AppTheme.teal, AppTheme.tealDeep]),
              borderRadius: BorderRadius.circular(20),
              border: Border.all(color: AppTheme.tealMint.withOpacity(.6)),
            ),
            child: Row(children: [
              const Icon(Icons.bed_rounded, color: Colors.white, size: 30),
              const SizedBox(width: 14),
              Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text('Choose your room & bed', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w800)),
                const SizedBox(height: 3),
                Text('You have joined $_hostelName. Pick a free bed to complete your stay.', style: GoogleFonts.dmSans(color: Colors.white.withOpacity(.85), fontSize: 12)),
              ])),
              const Icon(Icons.arrow_forward_ios_rounded, color: Colors.white, size: 16),
            ]),
          ),
        ),
      );

  Widget _residentStatusAndEmergency() {
    if (!ResponsiveShell.isWebPreview(context)) {
      return Column(
        children: [
          _membershipCard(),
          const SizedBox(height: 15),
          _emergencyAction(),
        ],
      );
    }

    return LayoutBuilder(
      builder: (context, constraints) {
        if (constraints.maxWidth < 900) {
          return Column(
            children: [
              _membershipCard(),
              const SizedBox(height: 15),
              Align(alignment: Alignment.centerLeft, child: _emergencyAction()),
            ],
          );
        }
        return Row(
          children: [
            Expanded(child: _membershipCard()),
            const SizedBox(width: 18),
            _emergencyAction(),
          ],
        );
      },
    );
  }

  Widget _emergencyAction() {
    final action = Material(
    color: Colors.transparent,
    borderRadius: BorderRadius.circular(19),
    child: InkWell(
      onTap: _openEmergency,
      borderRadius: BorderRadius.circular(19),
      child: Container(
        width: double.infinity,
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
        decoration: BoxDecoration(
          gradient: const LinearGradient(colors: [Color(0xFFB3261E), Color(0xFF8E1717)]),
          borderRadius: BorderRadius.circular(19),
          border: Border.all(color: const Color(0xFFFF8A80).withOpacity(.65)),
          boxShadow: [BoxShadow(color: const Color(0xFFB3261E).withOpacity(.25), blurRadius: 14, offset: const Offset(0, 5))],
        ),
        child: Row(children: [
          Container(
            width: 43,
            height: 43,
            decoration: BoxDecoration(color: Colors.white.withOpacity(.14), borderRadius: BorderRadius.circular(13)),
            child: const Icon(Icons.emergency_rounded, color: Colors.white, size: 25),
          ),
          const SizedBox(width: 13),
          Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text('Emergency Alert', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w800)),
            const SizedBox(height: 2),
            Text('Alert your warden and guardian', style: GoogleFonts.dmSans(color: Colors.white.withOpacity(.82), fontSize: 11)),
          ])),
          _sendingEmergency
              ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white))
              : const Icon(Icons.send_rounded, color: Colors.white, size: 18),
        ]),
      ),
    ),
    );
    return ResponsiveShell.isWebPreview(context)
        ? Align(
            alignment: Alignment.centerLeft,
            child: SizedBox(width: 390, child: action),
          )
        : action;
  }

  String _greeting() { final h = DateTime.now().hour; return h < 12 ? 'Good morning' : h < 17 ? 'Good afternoon' : 'Good evening'; }
  String _floorDisplay(dynamic value) {
    var floor = value?.toString().trim() ?? '';
    if (floor.isEmpty) return 'Floor —';
    while (floor.toLowerCase().startsWith('floor ')) {
      floor = floor.substring(6).trim();
    }
    return RegExp(r'\bfloor\b', caseSensitive: false).hasMatch(floor)
        ? floor
        : 'Floor $floor';
  }
  Widget _section(String title, String subtitle) => Column(crossAxisAlignment: CrossAxisAlignment.start, children: [Row(children: [Container(width: 5, height: 30, decoration: BoxDecoration(color: AppTheme.teal, borderRadius: BorderRadius.circular(4))), const SizedBox(width: 11), Text(title, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 18, fontWeight: FontWeight.w800))]), Padding(padding: const EdgeInsets.only(left: 16, top: 2), child: Text(subtitle, style: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 11)))]);
  int get _todayScanCount {
    final now = DateTime.now();
    return _attendanceItems.where((item) {
      if (item is! Map) return false;
      final row = Map<String, dynamic>.from(item);
      final raw = row['effective_occurred_at'] ?? row['occurred_at'];
      final occurredAt = DateTime.tryParse(raw?.toString() ?? '')?.toLocal();
      return occurredAt != null && occurredAt.year == now.year && occurredAt.month == now.month && occurredAt.day == now.day;
    }).length;
  }

  Widget _liveStats() {
    final totals = Map<String, dynamic>.from(_fees['totals'] as Map? ?? const {});
    final issues = _complaints.where((e) {
      final status = Map<String, dynamic>.from(e as Map)['status']?.toString().toLowerCase();
      return status != 'resolved' && status != 'closed';
    }).length;
    final desktop = ResponsiveShell.isWebPreview(context);
    return GridView.count(
      shrinkWrap: true,
      physics: const NeverScrollableScrollPhysics(),
      crossAxisCount: desktop ? 4 : 2,
      crossAxisSpacing: 12,
      mainAxisSpacing: 12,
      childAspectRatio: desktop ? 1.65 : 1.08,
      children: [
        _stat(Icons.bed_rounded, 'My room', '${_assignment['room_number'] ?? '—'}'),
        _stat(Icons.qr_code_scanner_rounded, 'Today scans', '$_todayScanCount'),
        _stat(Icons.receipt_long_rounded, 'Due balance', formatPkr(totals['remaining'])),
        _stat(Icons.report_problem_outlined, 'Open issues', '$issues'),
      ],
    );
  }

  Widget _quickAccess() {
    final desktop = ResponsiveShell.isWebPreview(context);
    return GridView.count(
      shrinkWrap: true,
      physics: const NeverScrollableScrollPhysics(),
      crossAxisCount: desktop ? 4 : 2,
      crossAxisSpacing: 13,
      mainAxisSpacing: 13,
      childAspectRatio: desktop ? 2.2 : 0.92,
      children: [
        _quickAccessTile(Icons.receipt_long_rounded, 'Hostel rent', 'View bills and payments', _feesPanel),
        _quickAccessTile(Icons.share_location_rounded, 'Share my location', 'Send your live location', () => Navigator.push(context, MaterialPageRoute(builder: (_) => const StudentLocationSharingScreen()))),
        _quickAccessTile(Icons.forum_rounded, 'Messages', 'Chat with your contacts', () => _chatChooser(context)),
        _quickAccessTile(Icons.qr_code_scanner_rounded, 'Gate attendance', 'Check in and out', () => _attendance(context)),
      ],
    );
  }

  Widget _quickAccessTile(IconData icon, String title, String subtitle, VoidCallback onTap) => Material(
        color: const Color(0xE603383A),
        borderRadius: BorderRadius.circular(19),
        child: InkWell(
          onTap: onTap,
          borderRadius: BorderRadius.circular(19),
          child: Container(
            padding: const EdgeInsets.symmetric(horizontal: 15, vertical: 13),
            decoration: BoxDecoration(
              borderRadius: BorderRadius.circular(19),
              border: Border.all(color: const Color(0x668AD7BF)),
            ),
            // Phone width: icon on top so the full title fits (no "H…").
            child: !ResponsiveShell.isWebPreview(context)
                ? Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    Row(children: [
                      Container(
                        width: 38,
                        height: 38,
                        decoration: BoxDecoration(color: const Color(0x1F4ED2AA), borderRadius: BorderRadius.circular(12)),
                        child: Icon(icon, color: AppTheme.tealMint, size: 20),
                      ),
                      const Spacer(),
                      const Icon(Icons.arrow_forward_ios_rounded, color: AppTheme.tealMint, size: 13),
                    ]),
                    const Spacer(),
                    Text(title, maxLines: 2, softWrap: true, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13, fontWeight: FontWeight.w800, height: 1.2)),
                    const SizedBox(height: 3),
                    Text(subtitle, maxLines: 2, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 10, height: 1.3)),
                  ])
                : Row(children: [
              Container(
                width: 42,
                height: 42,
                decoration: BoxDecoration(color: const Color(0x1F4ED2AA), borderRadius: BorderRadius.circular(13)),
                child: Icon(icon, color: AppTheme.tealMint, size: 21),
              ),
              const SizedBox(width: 11),
              Expanded(child: Column(mainAxisAlignment: MainAxisAlignment.center, crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text(title, maxLines: 1, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 12, fontWeight: FontWeight.w800)),
                const SizedBox(height: 3),
                Text(subtitle, maxLines: 2, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 10, height: 1.3)),
              ])),
              const SizedBox(width: 4),
              const Icon(Icons.arrow_forward_ios_rounded, color: AppTheme.tealMint, size: 13),
            ]),
          ),
        ),
      );
  Widget _stat(IconData icon, String label, String value) => Container(padding: const EdgeInsets.all(13), decoration: BoxDecoration(color: const Color(0xE603383A), border: Border.all(color: const Color(0x668AD7BF)), borderRadius: BorderRadius.circular(20)), child: Column(crossAxisAlignment: CrossAxisAlignment.start, mainAxisAlignment: MainAxisAlignment.center, children: [Container(width: 37, height: 33, decoration: BoxDecoration(color: const Color(0x1F4ED2AA), borderRadius: BorderRadius.circular(10)), child: Icon(icon, color: AppTheme.tealMint, size: 20)), const SizedBox(height: 8), FittedBox(fit: BoxFit.scaleDown, alignment: Alignment.centerLeft, child: Text(value, maxLines: 1, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w800))), Text(label, style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 10))]));
  Widget _studentDrawer() => Drawer(backgroundColor: const Color(0xFF003B39), child: SafeArea(child: ListView(padding: const EdgeInsets.all(14), children: [
    Container(padding: const EdgeInsets.all(18), decoration: BoxDecoration(color: const Color(0xD0002625), border: Border.all(color: const Color(0xFF2D6966)), borderRadius: BorderRadius.circular(24)), child: Row(children: [CircleAvatar(radius: 26, backgroundColor: AppTheme.teal, child: Text(_studentName.substring(0, 1).toUpperCase(), style: GoogleFonts.dmSans(color: Colors.white, fontSize: 24, fontWeight: FontWeight.w700))), const SizedBox(width: 13), Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [Text(_studentName, maxLines: 1, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800)), Text('Hostel Resident', style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 11)), const SizedBox(height: 7), Text(_hostelName, maxLines: 1, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: AppTheme.tealMint, fontSize: 11, fontWeight: FontWeight.w700))]))])),
    const SizedBox(height: 16),
    _drawerTile(Icons.grid_view_rounded, 'Dashboard', () {}),

    _drawerTile(Icons.badge_outlined, 'Personal records', () => _personalRecords(context)),
    _drawerTile(Icons.report_problem_outlined, 'Submit complaint', () => _complaint(context)),
    _drawerTile(Icons.travel_explore_rounded, 'Find hostels', () => Navigator.push(context, MaterialPageRoute(builder: (_) => const HostelDatasetDiscovery(initialLat: 33.6844, initialLng: 73.0479, locationEnabled: false, returnOnBack: true)))),
    _drawerTile(Icons.logout_rounded, 'Request to leave hostel', () => Navigator.push(context, MaterialPageRoute(builder: (_) => LeaveHostelScreen(hostelName: _hostelName)))),
    _drawerTile(Icons.qr_code_scanner_rounded, 'Gate attendance', () => _attendance(context)),
    _drawerTile(Icons.bed_outlined, 'Submit Room/Bed Change Request', () => _roomsAndBeds(context)),
    _drawerTile(Icons.campaign_rounded, 'Hostel announcements', () => _announcements(context)),
    _drawerTile(Icons.forum_outlined, 'Chats', () => _chatChooser(context)),
    _drawerTile(Icons.restaurant_menu_rounded, 'Mess TimeTable', () => _mealTimetable(context)),
    _drawerTile(Icons.receipt_long_rounded, 'Hostel Rent', _feesPanel),
    _drawerTile(Icons.gavel_rounded, 'My Penalties', () => Navigator.push(context, MaterialPageRoute<void>(builder: (_) => const StudentPenaltiesScreen()))),
    _drawerTile(Icons.share_location_rounded, 'Share my location', () => Navigator.push(context, MaterialPageRoute(builder: (_) => const StudentLocationSharingScreen()))),
    _drawerTile(Icons.psychology_alt_rounded, 'Select Roommate Match', () => _roommateSearch(context), smart: true),
    _drawerTile(Icons.smart_toy_outlined, 'AI Assistant', () => Navigator.push(context, MaterialPageRoute(builder: (_) => const ChatbotScreen())), smart: true),
    const SizedBox(height: 14), FilledButton.icon(style: FilledButton.styleFrom(backgroundColor: AppTheme.teal, minimumSize: const Size.fromHeight(53)), onPressed: _logout, icon: const Icon(Icons.logout_rounded), label: const Text('Logout')),
    const SizedBox(height: 8), TextButton.icon(style: TextButton.styleFrom(foregroundColor: const Color(0xFFFF8A80), minimumSize: const Size.fromHeight(44)), onPressed: () { Navigator.pop(context); showDeleteAccountDialog(context); }, icon: const Icon(Icons.delete_forever_rounded), label: const Text('Delete account'))
    ])));
  Widget _drawerTile(IconData icon, String label, VoidCallback onTap, {bool smart = false}) => Padding(padding: const EdgeInsets.only(bottom: 8), child: Material(color: const Color(0xB0003030), borderRadius: BorderRadius.circular(15), child: InkWell(onTap: () { Navigator.pop(context); onTap(); }, borderRadius: BorderRadius.circular(15), child: Container(padding: const EdgeInsets.symmetric(horizontal: 15, vertical: 14), decoration: BoxDecoration(border: Border.all(color: smart ? const Color(0xFF25807B) : const Color(0xFF15514E)), borderRadius: BorderRadius.circular(15)), child: Row(children: [Icon(icon, color: smart ? AppTheme.tealMint : const Color(0xFFBED3D0), size: 21), const SizedBox(width: 14), Expanded(child: Text(label, maxLines: 2, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: smart ? AppTheme.tealMint : Colors.white, fontSize: 13, fontWeight: FontWeight.w700)))])))));

  // Round 18: one tap sends the alert straight to the parent(s) and warden(s);
  // there is no separate emergency screen any more.
  bool _sendingEmergency = false;
  Future<void> _openEmergency() async {
    if (_sendingEmergency) return;
    setState(() => _sendingEmergency = true);
    ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Sending emergency alert…'), duration: Duration(seconds: 2)));
    Position? position;
    try {
      final permission = await Geolocator.checkPermission();
      if (permission == LocationPermission.whileInUse || permission == LocationPermission.always) {
        position = await Geolocator.getCurrentPosition(desiredAccuracy: LocationAccuracy.high, timeLimit: const Duration(seconds: 5));
      }
    } catch (_) {
      // Never delay an emergency because location is unavailable.
    }
    try {
      await Api().createStudentEmergency(
        latitude: position?.latitude,
        longitude: position?.longitude,
        accuracyMeters: position?.accuracy,
      );
      if (mounted) {
        ScaffoldMessenger.of(context).hideCurrentSnackBar();
        ScaffoldMessenger.of(context).showSnackBar(const SnackBar(
          backgroundColor: Color(0xFFB3261E),
          content: Text('Emergency alert sent to your guardian and warden.'),
        ));
      }
    } catch (error) {
      if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))));
    } finally {
      if (mounted) setState(() => _sendingEmergency = false);
    }
  }

  // ignore: unused_element
  Future<void> _confirmEmergency() async {
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (dialogContext) => Dialog(
        backgroundColor: Colors.transparent,
        insetPadding: const EdgeInsets.symmetric(horizontal: 24, vertical: 24),
        child: Container(
          constraints: const BoxConstraints(maxWidth: 440),
          padding: const EdgeInsets.all(22),
          decoration: BoxDecoration(
            gradient: const LinearGradient(
              begin: Alignment.topLeft,
              end: Alignment.bottomRight,
              colors: [Color(0xFF0A5352), Color(0xFF063B3D)],
            ),
            borderRadius: BorderRadius.circular(28),
            border: Border.all(color: const Color(0x665DCAA5)),
            boxShadow: const [
              BoxShadow(color: Color(0x66000000), blurRadius: 32, offset: Offset(0, 16)),
            ],
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Container(
                    width: 54,
                    height: 54,
                    decoration: BoxDecoration(
                      color: const Color(0x33FF6B62),
                      borderRadius: BorderRadius.circular(18),
                      border: Border.all(color: const Color(0x66FF8A80)),
                    ),
                    child: const Icon(Icons.emergency_rounded, color: Color(0xFFFF8A80), size: 29),
                  ),
                  const SizedBox(width: 14),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'EMERGENCY',
                          style: GoogleFonts.dmSans(
                            color: const Color(0xFFFFA39B),
                            fontSize: 10,
                            fontWeight: FontWeight.w800,
                            letterSpacing: 1.3,
                          ),
                        ),
                        const SizedBox(height: 3),
                        Text(
                          'Send an alert?',
                          style: GoogleFonts.dmSans(
                            color: Colors.white,
                            fontSize: 20,
                            fontWeight: FontWeight.w800,
                          ),
                        ),
                      ],
                    ),
                  ),
                  IconButton(
                    tooltip: 'Close',
                    onPressed: () => Navigator.pop(dialogContext, false),
                    icon: const Icon(Icons.close_rounded, color: Color(0xFFB7D8D4)),
                  ),
                ],
              ),
              const SizedBox(height: 18),
              Text(
                'Your linked guardian will be notified so they can check on you.',
                style: GoogleFonts.dmSans(
                  color: const Color(0xFFE3F2EF),
                  fontSize: 14,
                  height: 1.5,
                ),
              ),
              const SizedBox(height: 14),
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 13, vertical: 12),
                decoration: BoxDecoration(
                  color: const Color(0x26001E20),
                  borderRadius: BorderRadius.circular(16),
                  border: Border.all(color: const Color(0x335DCAA5)),
                ),
                child: Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Icon(Icons.location_on_rounded, color: AppTheme.tealMint, size: 20),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Text(
                        'Your current location will be included when it is available.',
                        style: GoogleFonts.dmSans(
                          color: const Color(0xFFB7D8D4),
                          fontSize: 12,
                          height: 1.4,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 22),
              Row(
                children: [
                  Expanded(
                    child: OutlinedButton(
                      onPressed: () => Navigator.pop(dialogContext, false),
                      style: OutlinedButton.styleFrom(
                        foregroundColor: Colors.white,
                        minimumSize: const Size.fromHeight(48),
                        side: const BorderSide(color: Color(0x667BAAA5)),
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(15)),
                      ),
                      child: const Text('Cancel'),
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    flex: 2,
                    child: FilledButton.icon(
                      onPressed: () => Navigator.pop(dialogContext, true),
                      style: FilledButton.styleFrom(
                        backgroundColor: const Color(0xFFB3261E),
                        foregroundColor: Colors.white,
                        minimumSize: const Size.fromHeight(48),
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(15)),
                      ),
                      icon: const Icon(Icons.emergency_rounded, size: 18),
                      label: const Text('Send alert'),
                    ),
                  ),
                ],
              ),
            ],
          ),
        ),
      ),
    );
    if (confirmed != true || !mounted) return;
    try {
      Position? alertPosition;
      try {
        if (await Geolocator.isLocationServiceEnabled()) {
          var permission = await Geolocator.checkPermission();
          if (permission == LocationPermission.denied) {
            permission = await Geolocator.requestPermission();
          }
          if (permission == LocationPermission.whileInUse ||
              permission == LocationPermission.always) {
            alertPosition = await Geolocator.getCurrentPosition(
              desiredAccuracy: LocationAccuracy.high,
              timeLimit: const Duration(seconds: 6),
            );
          }
        }
      } catch (_) {
        // Never delay or block an emergency alert if location is unavailable.
      }
      await Api().createStudentEmergency(
        latitude: alertPosition?.latitude,
        longitude: alertPosition?.longitude,
        accuracyMeters: alertPosition?.accuracy,
      );
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(SnackBar(
          content: Text(alertPosition == null
              ? 'Emergency alert sent. The location could not be captured.'
              : 'Emergency alert and alert-time location sent to your guardian.'),
        ));
      }
    } catch (error) {
      if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))));
    }
  }
  void _mealTimetable(BuildContext context) => Navigator.push(
        context,
        MaterialPageRoute(
          builder: (_) => StudentMessTimetableScreen(hostelName: _hostelName),
        ),
      );
  void _feesPanel() => Navigator.push(
        context,
        MaterialPageRoute<void>(
          builder: (_) => StudentHostelRentScreen(
            hostelName: _hostelName,
            onUploadReceipt: _uploadReceipt,
          ),
        ),
      );
  Future<void> _uploadReceipt(Map<String, dynamic> invoice) async {
    final invoiceId = int.tryParse(invoice['id'].toString());
    if (invoiceId == null) return;
    XFile? receipt;
    await _panel(context, StatefulBuilder(builder: (context, setLocal) => _form('Upload payment receipt', [
      const Text('Upload a clear image of your online payment evidence. The warden will verify it and record the payment details.', style: TextStyle(color: Color(0xFFB7D8D4))),
      const SizedBox(height: 4), OutlinedButton.icon(onPressed: () async { final picked = await ImagePicker().pickImage(source: ImageSource.gallery, imageQuality: 80, maxWidth: 1800); if (picked != null) setLocal(() => receipt = picked); }, icon: const Icon(Icons.photo_outlined), label: Text(receipt == null ? 'Choose receipt image' : receipt!.name)),
    ], 'Upload receipt', () async {
      if (receipt == null) throw Exception('Choose a receipt image.');
      final bytes = await receipt!.readAsBytes();
      if (bytes.length > 5 * 1024 * 1024) throw Exception('Receipt image must be 5 MB or smaller.');
      final extension = receipt!.name.split('.').last.toLowerCase();
      final mime = receipt!.mimeType?.startsWith('image/') == true
          ? receipt!.mimeType!
          : extension == 'png' ? 'image/png' : extension == 'webp' ? 'image/webp' : 'image/jpeg';
      await Api().submitFeeReceipt(invoiceId: invoiceId, filename: receipt!.name, contentType: mime, contentBase64: base64Encode(bytes));
      await _loadDashboard();
    })), title: 'Upload payment receipt');
  }
  String _shortDate(dynamic raw) { final parsed = DateTime.tryParse(raw?.toString() ?? ''); if (parsed == null) return '—'; final date = parsed.toLocal(); const months = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']; return '${date.day.toString().padLeft(2, '0')} ${months[date.month - 1]} ${date.year}'; }
  Widget _loadFailure() => Center(child: Padding(padding: const EdgeInsets.all(28), child: Column(mainAxisSize: MainAxisSize.min, children: [const Icon(Icons.cloud_off_rounded, color: AppTheme.tealMint, size: 48), const SizedBox(height: 12), Text(_loadError ?? 'Unable to load your portal', textAlign: TextAlign.center, style: const TextStyle(color: Colors.white)), const SizedBox(height: 14), FilledButton(onPressed: _loadDashboard, child: const Text('Try again'))])));
  Future<void> _logout() async { await Api().logout(); if (mounted) Navigator.of(context).pushNamedAndRemoveUntil(Routes.login, (_) => false); }

  Widget _membershipCard() => Container(
    padding: const EdgeInsets.all(16),
    decoration: BoxDecoration(color: AppTheme.tealDeep, borderRadius: BorderRadius.circular(21), border: Border.all(color: AppTheme.tealMint.withOpacity(.45))),
    child: Row(children: [
      const CircleAvatar(backgroundColor: Color(0x334ED2AA), child: Icon(Icons.verified_user_rounded, color: AppTheme.tealMint)),
      const SizedBox(width: 12),
      Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Text('Verified resident', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800)),
        const SizedBox(height: 3),
        Text('${_floorDisplay(_assignment['floor_label'])}  ·  Room ${_assignment['room_number'] ?? '—'}  ·  Bed ${_assignment['bed_number'] ?? '—'}', style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 12)),
      ])),
    ]),
  );

  Future<void> _attendance(BuildContext context) async {
    await Navigator.push(context, MaterialPageRoute(builder: (_) => const StudentQrAttendanceScreen()));
    if (mounted) _loadDashboard();
  }

  void _personalRecords(BuildContext context) => _panel(context, FutureBuilder<Map<String, dynamic>>(
    future: Api().getStudentProfile(),
    builder: (_, snapshot) {
      if (snapshot.hasError) {
        return _sheetBody('', _error(snapshot.error));
      }
      if (!snapshot.hasData) return const Center(child: Padding(padding: EdgeInsets.all(36), child: CircularProgressIndicator(color: AppTheme.teal)));
      final p = snapshot.data!;
      final assignment = _assignment;
      final floor = assignment['floor_label']?.toString().trim();
      final isWeb = ResponsiveShell.isWebPreview(context);
      return _sheetBody(
        '',
        Center(
          child: ConstrainedBox(
            constraints: BoxConstraints(maxWidth: isWeb ? 900 : double.infinity),
            child: ListView(
              children: [
                _recordSection('Resident details', Icons.person_outline_rounded, {
                  'Name': p['name'],
                  'Email': p['personal_email'],
                  'Phone number': p['phone'],
                  'CNIC': p['student_cnic'],
                }),
                _recordSection('Education', Icons.school_outlined, {
                  'University': p['university'],
                  'Degree': p['degree'],
                  'Admission date': p['admission_date'],
                }),
                _recordSection('Hostel accommodation', Icons.apartment_rounded, {
                  'Hostel': assignment['hostel_name'],
                  'Floor': floor == null || floor.isEmpty ? null : _floorDisplay(floor),
                  'Room': assignment['room_number'],
                  'Bed': assignment['bed_number'],
                }),
                ..._guardianSections(p),
                const SizedBox(height: 8),
                Center(
                  child: SizedBox(
                    width: isWeb ? 260 : double.infinity,
                    child: OutlinedButton.icon(
                      // Edit opens on top of this page, so Back returns here.
                      // After saving, this page reopens with the new details.
                      onPressed: () async {
                        final saved = await _editPersonalRecords(p);
                        if (!saved || !context.mounted) return;
                        Navigator.pop(context);
                        _personalRecords(this.context);
                      },
                      icon: const Icon(Icons.edit_outlined),
                      label: const Text('Edit my resident details'),
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
      );
    },
  ), title: 'Personal records');

  /// One section per guardian (linked logins and guardians on the booking form).
  List<Widget> _guardianSections(Map<String, dynamic> p) {
    final list = (p['guardians'] is List ? p['guardians'] as List : const [])
        .whereType<Map>()
        .map((g) => Map<String, dynamic>.from(g))
        .toList();
    if (list.isEmpty) {
      list.add({'name': p['parent_name'], 'relation': p['parent_relation'], 'phone': p['parent_phone'], 'email': p['parent_email']});
    }
    return [
      for (var i = 0; i < list.length; i++)
        _recordSection(list.length == 1 ? 'Guardian' : 'Guardian ${i + 1}', Icons.family_restroom_rounded, {
          'Name': list[i]['name'],
          'Relationship': list[i]['relation'],
          'Phone number': list[i]['phone'],
          'Email': list[i]['email'],
          // Round 19: every guardian shows their own CNIC and city.
          'CNIC': list[i]['cnic'] ?? (list.length == 1 ? p['parent_cnic'] : null),
          'City': list[i]['city'] ?? (list.length == 1 ? p['parent_city'] : null),
        }),
    ];
  }

  /// Returns true when the details were saved.
  Future<bool> _editPersonalRecords(Map<String, dynamic> current) async {
    var saved = false;
    final name = TextEditingController(text: current['name']?.toString() ?? '');
    final phone = TextEditingController(text: (current['phone']?.toString() ?? '').replaceAll(RegExp(r'[\s-]'), ''));
    final cnic = TextEditingController(text: (current['student_cnic']?.toString() ?? '').replaceAll('-', ''));
    final university = TextEditingController(text: current['university']?.toString() ?? '');
    final email = TextEditingController(text: current['personal_email']?.toString() ?? '');
    await _panel(context, _form('Edit personal records', [
      // 16.x: the student uploads their own CNIC picture here.
      const MyCnicUploadCard(),
      TextFormField(controller: name, inputFormatters: Validators.nameFormatters, autovalidateMode: AutovalidateMode.onUserInteraction, validator: (v) => Validators.personName(v), decoration: const InputDecoration(labelText: 'Name', helperText: 'Letters and spaces only')),
      TextFormField(controller: phone, keyboardType: TextInputType.phone, inputFormatters: Validators.phoneFormatters, autovalidateMode: AutovalidateMode.onUserInteraction, validator: (v) => Validators.phone(v), decoration: const InputDecoration(labelText: 'Phone number', hintText: '03XXXXXXXXX', helperText: '11 digits starting with 03')),
      TextFormField(controller: cnic, keyboardType: TextInputType.number, inputFormatters: Validators.cnicFormatters, autovalidateMode: AutovalidateMode.onUserInteraction, validator: (v) => Validators.cnic(v), decoration: const InputDecoration(labelText: 'CNIC', hintText: '13 digits, no dashes')),
      TextFormField(controller: email, keyboardType: TextInputType.emailAddress, autovalidateMode: AutovalidateMode.onUserInteraction, validator: (v) => Validators.email(v, required: false), decoration: const InputDecoration(labelText: 'Email')),
      TextFormField(controller: university, inputFormatters: [LengthLimitingTextInputFormatter(120)], autovalidateMode: AutovalidateMode.onUserInteraction, validator: (v) => Validators.place(v, label: 'University'), decoration: const InputDecoration(labelText: 'University')),
    ], 'Save details', () async {
      final mail = email.text.trim();
      final problem = Validators.personName(name.text) ?? Validators.phone(phone.text) ?? Validators.cnic(cnic.text) ?? Validators.email(mail, required: false) ?? Validators.place(university.text, label: 'University');
      if (problem != null) throw Exception(problem);
      await Api().updateStudentProfile({'name': name.text.trim(), 'phone': phone.text.trim(), 'student_cnic': cnic.text.replaceAll('-', '').trim(), 'university': university.text.trim(), if (mail.isNotEmpty) 'personal_email': mail});
      saved = true;
      await _loadDashboard();
    }), title: 'Edit personal records');
    return saved;
  }

  void _roomsAndBeds(BuildContext context) => Navigator.push(
        context,
        MaterialPageRoute<void>(
          builder: (_) => StudentBedAvailabilityScreen(
            hostelId: _hostelId,
            hostelName: _hostelName,
          ),
        ),
      );

  void _roommateChat(BuildContext context) => Navigator.push(
        context,
        MaterialPageRoute<void>(
          builder: (_) => StudentChatsScreen(hostelId: _hostelId, hostelName: _hostelName),
        ),
      );

  void _roommateSearch(BuildContext context) => Navigator.push(
        context,
        MaterialPageRoute<void>(
          builder: (_) => StudentRoommateSearchScreen(
            hostelId: _hostelId,
            hostelName: _hostelName,
          ),
        ),
      );

  void _announcements(BuildContext context) => Navigator.push(
    context,
    MaterialPageRoute(
      builder: (_) => StudentAnnouncementsScreen(
        hostelId: _hostelId,
        hostelName: _hostelName,
      ),
    ),
  );

  Future<void> _roomChange(BuildContext context) async {
    final reason = TextEditingController();
    final data = await Future.wait([_safe(Api().getBedAvailability(_hostelId)), _safe(Api().getStudentRoomChangeRequests())]);
    var response = data[0] as Map<String, dynamic>?;
    var requests = List<dynamic>.from(data[1] as List? ?? const []);
    if (!context.mounted) return;
    var refreshingRoomChange = false;
    bool isSelectableBed(dynamic value) {
      final bed = Map<String, dynamic>.from(value as Map);
      return bed['status'] == 'available' && bed['is_current_bed'] != true;
    }
    List<dynamic> availableRooms(Map<String, dynamic>? result) => List<dynamic>.from(result?['rooms'] as List? ?? const []).where((item) {
      final room = Map<String, dynamic>.from(item as Map);
      return List<dynamic>.from(room['beds'] as List? ?? const []).any(isSelectableBed);
    }).toList();
    var rooms = availableRooms(response);
    String? roomId;
    String? bedNumber;
    _panel(context, StatefulBuilder(builder: (context, setLocal) {
      return _form('Request room / bed change', [
        const Text('Choose from the rooms and beds that are currently free. The warden reviews every request.', style: TextStyle(color: Color(0xFFB7D8D4))),
        const SizedBox(height: 14),
        const Text('Available rooms and beds', style: TextStyle(color: Colors.white, fontWeight: FontWeight.w800)),
        const SizedBox(height: 8),
        if (rooms.isEmpty)
          const Text('No available beds are listed right now. Refresh availability and try again later.', style: TextStyle(color: Color(0xFFB7D8D4), fontSize: 12))
        else
          ...rooms.map((item) {
            final room = Map<String, dynamic>.from(item as Map);
            final availableBeds = List<dynamic>.from(room['beds'] as List? ?? const []).where(isSelectableBed).toList();
            final id = room['id'].toString();
            return Container(
              margin: const EdgeInsets.only(bottom: 9),
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: const Color(0xB000292A),
                borderRadius: BorderRadius.circular(16),
                border: Border.all(color: const Color(0x332ED6B0)),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text('${_floorDisplay(room['floor_label'])} · Room ${room['room_number']}', style: const TextStyle(color: Colors.white, fontWeight: FontWeight.w800)),
                  Text('${availableBeds.length} ${availableBeds.length == 1 ? 'bed' : 'beds'} available', style: const TextStyle(color: Color(0xFF9FC1BE), fontSize: 11)),
                  const SizedBox(height: 7),
                  Wrap(
                    spacing: 7,
                    runSpacing: 2,
                    children: availableBeds.map((rawBed) {
                      final bed = Map<String, dynamic>.from(rawBed as Map);
                      final number = bed['bed_number'].toString();
                      final chosen = roomId == id && bedNumber == number;
                      return ChoiceChip(
                        label: Text('Bed $number'),
                        selected: chosen,
                        onSelected: (_) => setLocal(() { roomId = id; bedNumber = number; }),
                        selectedColor: AppTheme.teal,
                        backgroundColor: const Color(0xFF103F3F),
                        labelStyle: TextStyle(color: chosen ? Colors.white : const Color(0xFFB7D8D4), fontWeight: FontWeight.w700),
                        side: BorderSide(color: chosen ? AppTheme.tealMint : const Color(0x553F9F8E)),
                      );
                    }).toList(),
                  ),
                ],
              ),
            );
          }),
        const SizedBox(height: 12), TextField(controller: reason, maxLines: 4, maxLength: 2000, decoration: const InputDecoration(labelText: 'Reason for the request')),
        const SizedBox(height: 14),
        const Divider(color: Color(0xFF2D6966)),
        Row(
          children: [
            const Expanded(
              child: Text(
                'My room / bed requests',
                style: TextStyle(color: Colors.white, fontWeight: FontWeight.w800),
              ),
            ),
            IconButton(
              tooltip: 'Refresh requests and available beds',
              onPressed: refreshingRoomChange
                  ? null
                  : () async {
                      setLocal(() => refreshingRoomChange = true);
                      try {
                        final latest = await Future.wait([
                          Api().getBedAvailability(_hostelId),
                          Api().getStudentRoomChangeRequests(),
                        ]);
                        if (!context.mounted) return;
                        response = Map<String, dynamic>.from(latest[0] as Map);
                        requests = List<dynamic>.from(latest[1] as List? ?? const []);
                        rooms = availableRooms(response);
                        final selectedBedStillFree = rooms.any((item) {
                          final room = Map<String, dynamic>.from(item as Map);
                          return room['id'].toString() == roomId &&
                              List<dynamic>.from(room['beds'] as List? ?? const [])
                                  .where(isSelectableBed)
                                  .any((bed) =>
                                      Map<String, dynamic>.from(bed as Map)['bed_number'].toString() == bedNumber);
                        });
                        if (roomId != null && !selectedBedStillFree) {
                          roomId = null;
                          bedNumber = null;
                        }
                        setLocal(() => refreshingRoomChange = false);
                      } catch (_) {
                        if (!context.mounted) return;
                        setLocal(() => refreshingRoomChange = false);
                        ScaffoldMessenger.of(context)
                          ..hideCurrentSnackBar()
                          ..showSnackBar(
                            const SnackBar(
                              content: Text('Could not refresh room requests. Please try again.'),
                            ),
                          );
                      }
                    },
              icon: refreshingRoomChange
                  ? const SizedBox(
                      width: 18,
                      height: 18,
                      child: CircularProgressIndicator(
                        strokeWidth: 2,
                        color: AppTheme.tealMint,
                      ),
                    )
                  : const Icon(Icons.refresh_rounded, color: AppTheme.tealMint),
            ),
          ],
        ),
        if (requests.isEmpty)
          const Padding(
            padding: EdgeInsets.only(top: 8),
            child: Text(
              'You have not sent any room or bed change requests yet.',
              style: TextStyle(color: Color(0xFFB7D8D4), fontSize: 12),
            ),
          )
        else
          ...requests.take(5).map((item) {
            final request = Map<String, dynamic>.from(item as Map);
            final target = request['room_number'] == null
                ? 'Selected room / bed'
                : '${_floorDisplay(request['floor_label'])} · Room ${request['room_number']} · Bed ${request['requested_bed_number']}';
            return ListTile(
              dense: true,
              contentPadding: EdgeInsets.zero,
              title: Text(
                'Request from ${_shortDate(request['created_at'])}',
                style: const TextStyle(color: Colors.white, fontWeight: FontWeight.w700),
              ),
              subtitle: Text(
                '$target\n${request['reason'] ?? ''}',
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
                style: const TextStyle(color: Color(0xFFB7D8D4)),
              ),
              trailing: Text(
                '${request['status'] ?? 'pending'}'.toUpperCase(),
                style: const TextStyle(
                  color: AppTheme.tealMint,
                  fontWeight: FontWeight.w800,
                  fontSize: 10,
                ),
              ),
            );
          }),
      ], 'Send request to warden', () async {
        if (roomId == null || bedNumber == null) throw Exception('Choose an available room and bed.');
        if (reason.text.trim().length < 3) throw Exception('Please enter a reason of at least 3 characters.');
        await Api().createRoomChangeRequest(hostelId: _hostelId, reason: reason.text, requestedRoomId: int.parse(roomId!), requestedBedNumber: bedNumber!); await _loadDashboard();
      });
    }), title: 'Request room / bed change');
  }

  void _complaint(BuildContext context) {
    final description = TextEditingController(); final images = <XFile>[]; var isAnonymous = false; var refreshingComplaints = false;
    var selectedComplaintDate = DateUtils.dateOnly(DateTime.now());
    _panel(context, StatefulBuilder(builder: (context, setLocal) {
      final complaintsForDate = _complaints.where((item) {
        if (item is! Map) return false;
        final complaint = Map<String, dynamic>.from(item);
        final submitted = DateTime.tryParse(
          complaint['created_at']?.toString() ?? '',
        )?.toLocal();
        return submitted != null &&
            DateUtils.isSameDay(submitted, selectedComplaintDate);
      }).toList();
      final today = DateUtils.isSameDay(selectedComplaintDate, DateTime.now());
      return _form('Submit a complaint', [
      const Text('Describe the issue and add up to three images. The warden will review its status.', style: TextStyle(color: Color(0xFFB7D8D4))),
      const SizedBox(height: 10), TextField(controller: description, maxLines: 5, maxLength: 4000, decoration: const InputDecoration(hintText: 'Describe the issue clearly')),
      SwitchListTile.adaptive(value: isAnonymous, onChanged: (value) => setLocal(() => isAnonymous = value), contentPadding: EdgeInsets.zero, activeColor: AppTheme.tealMint, title: const Text('Submit anonymously', style: TextStyle(color: Colors.white, fontWeight: FontWeight.w700)), subtitle: const Text('Your identity is hidden from wardens and the owner. StayBuddy keeps it protected only for safety, abuse prevention and lawful requests.', style: TextStyle(color: Color(0xFFB7D8D4), fontSize: 12)),),
      Wrap(spacing: 8, children: [
        OutlinedButton.icon(onPressed: images.length >= 3 ? null : () async { final picked = await ImagePicker().pickMultiImage(imageQuality: 65, maxWidth: 1280); setLocal(() => images.addAll(picked.take(3 - images.length))); }, icon: const Icon(Icons.add_photo_alternate_outlined), label: Text('Add images (${images.length}/3)')),
        ...images.asMap().entries.map((entry) => InputChip(label: Text('Image ${entry.key + 1}'), onDeleted: () => setLocal(() => images.removeAt(entry.key)))),
      ]),
      const SizedBox(height: 14), const Divider(color: Color(0xFF2D6966)), const SizedBox(height: 8),
        Row(children: [
          const Expanded(child: Text('My Complaints', style: TextStyle(color: Colors.white, fontWeight: FontWeight.w800))),
          Tooltip(
            message: 'Refresh complaint statuses',
            child: Material(
              color: Colors.transparent,
              child: InkWell(
                customBorder: const CircleBorder(),
                onTap: refreshingComplaints ? null : () async {
                  setLocal(() => refreshingComplaints = true);
                  try {
                    final latest = await Api().getComplaints();
                    if (!mounted || !context.mounted) return;
                    setState(() => _complaints = latest);
                    setLocal(() => refreshingComplaints = false);
                    ScaffoldMessenger.of(context)
                      ..hideCurrentSnackBar()
                      ..showSnackBar(const SnackBar(content: Text('Complaint statuses refreshed.')));
                  } catch (_) {
                    if (!context.mounted) return;
                    setLocal(() => refreshingComplaints = false);
                    ScaffoldMessenger.of(context)
                      ..hideCurrentSnackBar()
                      ..showSnackBar(const SnackBar(content: Text('Could not refresh complaints. Please try again.')));
                  }
                },
                child: Container(
                  width: 40,
                  height: 40,
                  decoration: BoxDecoration(
                    shape: BoxShape.circle,
                    color: Colors.white.withOpacity(.10),
                    border: Border.all(color: Colors.white.withOpacity(.22)),
                  ),
                  child: Center(
                    child: refreshingComplaints
                        ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2, color: AppTheme.tealMint))
                        : const Icon(Icons.refresh_rounded, color: Colors.white, size: 20),
                  ),
                ),
              ),
            ),
          ),
        ]),
        const SizedBox(height: 12),
        _studentDaySelector(
          date: selectedComplaintDate,
          onPrevious: selectedComplaintDate.isAfter(DateTime(2000))
              ? () => setLocal(() => selectedComplaintDate =
                  selectedComplaintDate.subtract(const Duration(days: 1)))
              : null,
          onNext: today
              ? null
              : () => setLocal(() => selectedComplaintDate =
                  selectedComplaintDate.add(const Duration(days: 1))),
          onChooseDate: () async {
            final todayDate = DateUtils.dateOnly(DateTime.now());
            final picked = await showCompactDatePicker(
              context: context,
              initialDate: selectedComplaintDate,
              firstDate: DateTime(2000),
              lastDate: todayDate,
              helpText: 'Choose a complaint date',
            );
            if (picked != null && context.mounted) {
              setLocal(
                () => selectedComplaintDate = DateUtils.dateOnly(picked),
              );
            }
          },
          subtitle: 'Daily complaints · Tap to choose a date',
        ),
        const SizedBox(height: 6),
        Text(
          'Complaints submitted ${_shortDate(selectedComplaintDate)}',
          style: const TextStyle(color: Color(0xFF9FC1BE), fontSize: 10),
        ),
        if (_complaints.isEmpty)
          const Padding(
            padding: EdgeInsets.only(top: 10),
            child: Text('You have not submitted any complaints yet.', style: TextStyle(color: Color(0xFFB7D8D4), fontSize: 12)),
          ),
        if (_complaints.isNotEmpty && complaintsForDate.isEmpty)
          Padding(
            padding: const EdgeInsets.only(top: 10),
            child: Text(
              today
                  ? 'No complaints were submitted today.'
                  : 'No complaints were submitted on this date.',
              style: const TextStyle(color: Color(0xFFB7D8D4), fontSize: 12),
            ),
          ),
        ...complaintsForDate.map((item) {
          final complaint = Map<String, dynamic>.from(item as Map);
          final rawStatus = (complaint['status']?.toString() ?? 'open').toLowerCase();
          final status = rawStatus == 'in_progress'
              ? 'Accepted · In progress'
              : rawStatus == 'resolved'
                  ? 'Resolved'
                  : rawStatus == 'closed'
                      ? 'Closed'
                      : rawStatus == 'open'
                          ? 'Awaiting review'
                          : rawStatus.replaceAll('_', ' ');
          final statusColor = rawStatus == 'resolved' || rawStatus == 'closed'
              ? AppTheme.tealMint
              : rawStatus == 'in_progress'
                  ? const Color(0xFF85D9FF)
                  : const Color(0xFFFFCA70);
          final category = complaint['category']?.toString().trim() ?? '';
          final resolvedAt = complaint['resolved_at'];
          return Container(
            margin: const EdgeInsets.only(top: 10),
            padding: const EdgeInsets.all(14),
            decoration: BoxDecoration(
              color: const Color(0xFF07393C),
              border: Border.all(color: const Color(0xFF2D6966)),
              borderRadius: BorderRadius.circular(17),
            ),
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Expanded(child: Text(category.isEmpty ? 'Complaint' : '${category[0].toUpperCase()}${category.substring(1)} complaint', style: const TextStyle(color: Colors.white, fontWeight: FontWeight.w800))),
                const SizedBox(width: 8),
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                  decoration: BoxDecoration(color: statusColor.withOpacity(.13), borderRadius: BorderRadius.circular(20)),
                  child: Text(status, textAlign: TextAlign.center, style: TextStyle(color: statusColor, fontWeight: FontWeight.w800, fontSize: 10)),
                ),
              ]),
              const SizedBox(height: 12),
              Text(
                '${complaint['description'] ?? ''}',
                softWrap: true,
                style: const TextStyle(color: Color(0xFFE6F2F0), fontSize: 13, height: 1.5),
              ),
              const SizedBox(height: 13),
              _complaintTimeRow(Icons.schedule_rounded, 'Submitted', complaint['created_at']),
              if (resolvedAt != null) ...[
                const SizedBox(height: 8),
                _complaintTimeRow(Icons.check_circle_outline_rounded, 'Resolved', resolvedAt),
              ],
              // "Updates & replies" and "Review resolution" were removed (round 15/16).
            ]),
          );
        }),
    ], 'Submit complaint', () async {
      if (description.text.trim().length < 3) throw Exception('Describe the issue in at least 3 characters.');
      final encoded = <String>[]; for (final image in images) { final bytes = await image.readAsBytes(); if (bytes.length > 1500000) throw Exception('Each image must be 1.5 MB or smaller.'); encoded.add('data:image/jpeg;base64,${base64Encode(bytes)}'); }
      await Api().fileComplaint(hostelId: _hostelId, category: 'general', severity: 'medium', description: description.text, attachments: encoded, isAnonymous: isAnonymous); await _loadDashboard();
    });
    }), title: 'Submit a complaint');
  }

  Widget _studentDaySelector({
    required DateTime date,
    required VoidCallback? onPrevious,
    required VoidCallback? onNext,
    required VoidCallback onChooseDate,
    required String subtitle,
  }) => Container(
    padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 7),
    decoration: BoxDecoration(
      color: const Color(0xFF07393C),
      borderRadius: BorderRadius.circular(16),
      border: Border.all(color: const Color(0x668AD7BF)),
    ),
    child: Row(
      children: [
        IconButton(
          tooltip: 'Previous day',
          onPressed: onPrevious,
          icon: const Icon(Icons.chevron_left_rounded),
          color: AppTheme.tealMint,
        ),
        Expanded(
          child: InkWell(
            onTap: onChooseDate,
            borderRadius: BorderRadius.circular(12),
            child: Padding(
              padding: const EdgeInsets.symmetric(vertical: 5),
              child: Column(
                children: [
                  Row(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      const Icon(Icons.calendar_month_rounded, color: AppTheme.tealMint, size: 16),
                      const SizedBox(width: 6),
                      Flexible(
                        child: Text(
                          _fullDateTime(date).split(' · ').first,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          textAlign: TextAlign.center,
                          style: const TextStyle(color: Colors.white, fontSize: 11, fontWeight: FontWeight.w800),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 3),
                  Text(
                    subtitle,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(color: Color(0xFF9FC1BE), fontSize: 9),
                  ),
                ],
              ),
            ),
          ),
        ),
        IconButton(
          tooltip: 'Next day',
          onPressed: onNext,
          icon: const Icon(Icons.chevron_right_rounded),
          color: AppTheme.tealMint,
          disabledColor: Colors.white24,
        ),
      ],
    ),
  );

  void _chatChooser(BuildContext context) {
    Navigator.of(context).push(MaterialPageRoute<void>(
      builder: (_) => StudentChatsScreen(hostelId: _hostelId, hostelName: _hostelName),
    ));
  }

  Future<void> _panel(BuildContext context, Widget child, {required String title}) async {
    final theme = ThemeData.dark().copyWith(
      colorScheme: const ColorScheme.dark(primary: AppTheme.tealMint, surface: Color(0xFF003B39), onSurface: Colors.white),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: const Color(0xFF062B2B),
        hintStyle: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE)),
        labelStyle: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4)),
        enabledBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(16), borderSide: const BorderSide(color: Color(0x668AD7BF))),
        focusedBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(16), borderSide: const BorderSide(color: AppTheme.tealMint)),
      ),
    );
    await Navigator.of(context).push<void>(MaterialPageRoute<void>(
      builder: (_) => Theme(data: theme, child: _StudentFeaturePage(title: title, child: child)),
    ));
  }

  Widget _sheetBody(String title, Widget body) => Padding(
    padding: const EdgeInsets.fromLTRB(20, 12, 20, 24),
    child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
      if (title.isNotEmpty) ...[
        Text(title, style: GoogleFonts.dmSans(fontSize: 24, fontWeight: FontWeight.w700, color: Colors.white)),
        const SizedBox(height: 14),
      ],
      Expanded(child: body),
    ]),
  );

  Widget _recordSection(String title, IconData icon, Map<String, dynamic> fields) {
    final rows = fields.entries.where((entry) {
      final value = entry.value?.toString().trim() ?? '';
      return value.isNotEmpty && value != '—' && value.toLowerCase() != 'null';
    }).toList();
    if (rows.isEmpty) return const SizedBox.shrink();
    return Container(
      margin: const EdgeInsets.only(bottom: 14),
      decoration: BoxDecoration(
        color: const Color(0xB000292A),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: const Color(0x332ED6B0)),
      ),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(15, 14, 15, 8),
          child: Row(children: [
            Icon(icon, color: AppTheme.tealMint, size: 19),
            const SizedBox(width: 9),
            Text(title, style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 14)),
          ]),
        ),
        ...rows.map((entry) => _recordRow(entry.key, entry.value.toString().trim())),
      ]),
    );
  }

  Widget _recordRow(String label, String value) => Padding(
    padding: const EdgeInsets.symmetric(horizontal: 15, vertical: 11),
    child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
      Expanded(flex: 4, child: Text(label, style: const TextStyle(color: Color(0xFF8FB4B0), fontSize: 12, fontWeight: FontWeight.w600))),
      const SizedBox(width: 12),
      Expanded(flex: 6, child: Text(label == 'Relationship' && value.isNotEmpty ? '${value[0].toUpperCase()}${value.substring(1)}' : value, textAlign: TextAlign.end, style: const TextStyle(color: Colors.white, fontSize: 12, fontWeight: FontWeight.w700))),
    ]),
  );

  String _fullDateTime(dynamic raw) {
    final parsed = DateTime.tryParse(raw?.toString() ?? '');
    if (parsed == null) return 'Date unavailable';
    final date = parsed.toLocal();
    const weekdays = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
    const months = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
    final hour = date.hour % 12 == 0 ? 12 : date.hour % 12;
    final minute = date.minute.toString().padLeft(2, '0');
    final period = date.hour < 12 ? 'AM' : 'PM';
    return '${weekdays[date.weekday - 1]}, ${date.day} ${months[date.month - 1]} ${date.year} · $hour:$minute $period';
  }

  Widget _complaintTimeRow(IconData icon, String label, dynamic value) => Row(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      Icon(icon, color: AppTheme.tealMint, size: 16),
      const SizedBox(width: 8),
      Text('$label: ', style: const TextStyle(color: Color(0xFF8FB4B0), fontSize: 11, fontWeight: FontWeight.w700)),
      Expanded(child: Text(_fullDateTime(value), style: const TextStyle(color: Color(0xFFB7D8D4), fontSize: 11, height: 1.35))),
    ],
  );
  Widget _error(Object? error) => Center(child: Text(error.toString().replaceFirst('Exception: ', ''), textAlign: TextAlign.center, style: const TextStyle(color: Color(0xFFB7D8D4))));
  Widget _form(String title, List<Widget> fields, String label, Future<void> Function() submit) => _HubForm(title: title, fields: fields, actionLabel: label, submit: submit);
}

class _HubForm extends StatefulWidget { const _HubForm({required this.title, required this.fields, required this.actionLabel, required this.submit}); final String title; final List<Widget> fields; final String actionLabel; final Future<void> Function() submit; @override State<_HubForm> createState() => _HubFormState(); }
class _StudentFeaturePage extends StatelessWidget {
  const _StudentFeaturePage({required this.title, required this.child});
  final String title;
  final Widget child;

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
          child: Column(children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(12, 8, 18, 8),
              child: Row(children: [
                IconButton(
                  onPressed: () => Navigator.pop(context),
                  icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
                  style: IconButton.styleFrom(backgroundColor: const Color(0x33000000), minimumSize: const Size(44, 44)),
                ),
                const SizedBox(width: 10),
                Text(title, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w800)),
              ]),
            ),
            Expanded(
              child: Align(
                alignment: Alignment.topCenter,
                child: SizedBox(
                  width: ResponsiveShell.isWebPreview(context)
                      ? 900
                      : double.infinity,
                  child: child,
                ),
              ),
            ),
          ]),
        ),
      ),
    ),
  );
}

class _HubFormState extends State<_HubForm> {
  bool _saving = false;
  String? _error;

  List<Widget> _spacedFields() {
    final children = <Widget>[];
    for (var index = 0; index < widget.fields.length; index++) {
      final field = widget.fields[index];
      children.add(field);
      if (index < widget.fields.length - 1 && field is! SizedBox) {
        children.add(const SizedBox(height: 14));
      }
    }
    return children;
  }

  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.fromLTRB(20, 14, 20, 28),
    child: SingleChildScrollView(
      child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
        Padding(
          padding: const EdgeInsets.only(left: 2, bottom: 16),
          child: Text(widget.title, style: GoogleFonts.dmSans(fontSize: 24, fontWeight: FontWeight.w700, color: Colors.white)),
        ),
        Container(
          padding: const EdgeInsets.all(16),
          decoration: BoxDecoration(
            color: const Color(0xB000292A),
            borderRadius: BorderRadius.circular(22),
            border: Border.all(color: const Color(0x332ED6B0)),
          ),
          child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: _spacedFields()),
        ),
        if (_error != null) Padding(padding: const EdgeInsets.only(top: 6), child: Text(_error!, style: const TextStyle(color: Color(0xFFFF9B94)))),
        const SizedBox(height: 18),
        Center(
          child: SizedBox(
            width: ResponsiveShell.isWebPreview(context)
                ? 260
                : double.infinity,
            child: ElevatedButton(
              style: ElevatedButton.styleFrom(backgroundColor: AppTheme.teal, foregroundColor: Colors.white, padding: const EdgeInsets.symmetric(vertical: 14)),
              onPressed: _saving ? null : () async {
                setState(() { _saving = true; _error = null; });
                try {
                  await widget.submit();
                  if (!mounted) return;
                  final messenger = ScaffoldMessenger.of(context);
                  Navigator.pop(context);
                  messenger.showSnackBar(const SnackBar(content: Text('Saved successfully.')));
                } catch (e) {
                  if (mounted) setState(() => _error = e.toString().replaceFirst('Exception: ', ''));
                } finally {
                  if (mounted) setState(() => _saving = false);
                }
              },
              child: _saving ? const SizedBox(width: 20, height: 20, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white)) : Text(widget.actionLabel),
            ),
          ),
        ),
      ]),
    ),
  );
}

class _StudentChatContactsScreen extends StatefulWidget {
  const _StudentChatContactsScreen({
    required this.hostelId,
    required this.hostelName,
    required this.recipientType,
  });

  final int hostelId;
  final String hostelName;
  final String recipientType;

  @override
  State<_StudentChatContactsScreen> createState() =>
      _StudentChatContactsScreenState();
}

class _StudentChatContactsScreenState extends State<_StudentChatContactsScreen> {
  List<Map<String, dynamic>> _contacts = const [];
  bool _loading = true;
  bool _opening = false;
  String? _error;

  String get _title => widget.recipientType == 'parent'
      ? 'Chat with guardian'
      : 'Chat with warden';

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final result = await Api().getStudentChatContacts(widget.hostelId);
      final key = widget.recipientType == 'parent' ? 'parents' : 'wardens';
      final contacts = List<dynamic>.from(result[key] as List? ?? const [])
          .whereType<Map>()
          .map((item) => Map<String, dynamic>.from(item))
          .toList();
      if (mounted) setState(() => _contacts = contacts);
    } catch (error) {
      if (mounted) {
        setState(() => _error = error.toString().replaceFirst('Exception: ', ''));
      }
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  Future<void> _open(Map<String, dynamic> contact) async {
    if (_opening) return;
    setState(() => _opening = true);
    try {
      final response = await Api().openStudentConversation(
        hostelId: widget.hostelId,
        recipientType: widget.recipientType,
        recipientUserId: int.parse('${contact['id']}'),
      );
      final conversation = Map<String, dynamic>.from(
        response['conversation'] as Map,
      );
      if (!mounted) return;
      await Navigator.push(
        context,
        MaterialPageRoute(
          builder: (_) => _StudentChatScreen(
            conversationId: int.parse('${conversation['id']}'),
            hostelName: widget.hostelName,
            recipientName: contact['name']?.toString() ?? 'Contact',
            label: _title,
          ),
        ),
      );
    } catch (error) {
      if (mounted) {
        setState(() => _error = error.toString().replaceFirst('Exception: ', ''));
      }
    } finally {
      if (mounted) setState(() => _opening = false);
    }
  }

  @override
  Widget build(BuildContext context) => ResponsiveShell(
    child: Scaffold(
      backgroundColor: Colors.transparent,
      body: VideoBackground(
        assetPath: 'assets/images/background.mp4',
        overlayOpacity: .22,
        tintColor: AppTheme.tealDeep,
        tintOpacity: .12,
        cardMargin: const EdgeInsets.all(12),
        cardRadius: 30,
        cardColor: const Color(0x88003331),
        child: SafeArea(
          child: Column(
            children: [
              Padding(
                padding: const EdgeInsets.fromLTRB(12, 8, 16, 14),
                child: Row(
                  children: [
                    IconButton(
                      onPressed: () => Navigator.pop(context),
                      icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(_title, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 18, fontWeight: FontWeight.w800)),
                          Text(widget.hostelName, style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 11)),
                        ],
                      ),
                    ),
                    IconButton(
                      onPressed: _loading ? null : _load,
                      tooltip: 'Refresh contacts',
                      icon: const Icon(Icons.refresh_rounded, color: AppTheme.tealMint),
                    ),
                  ],
                ),
              ),
              if (_error != null)
                Padding(
                  padding: const EdgeInsets.fromLTRB(18, 0, 18, 8),
                  child: Text(_error!, style: const TextStyle(color: Color(0xFFFF9B94))),
                ),
              Expanded(
                child: Center(
                  child: SizedBox(
                    width: double.infinity,
                    child: _loading
                        ? const Center(child: CircularProgressIndicator(color: AppTheme.tealMint))
                        : _contacts.isEmpty
                            ? Center(
                                child: Padding(
                                  padding: const EdgeInsets.all(24),
                                  child: Text(
                                    widget.recipientType == 'parent'
                                        ? 'No active guardian accounts are linked to your profile.'
                                        : 'No active wardens are registered for this hostel.',
                                    textAlign: TextAlign.center,
                                    style: GoogleFonts.dmSans(
                                      color: const Color(0xFFB7D8D4),
                                    ),
                                  ),
                                ),
                              )
                            : ListView.separated(
                                padding: const EdgeInsets.fromLTRB(18, 4, 18, 24),
                                itemCount: _contacts.length,
                                separatorBuilder: (_, __) =>
                                    const SizedBox(height: 9),
                                itemBuilder: (_, index) {
                                  final contact = _contacts[index];
                                  final subtitle =
                                      widget.recipientType == 'parent'
                                          ? (contact['relationship']?.toString() ??
                                              'Parent/guardian')
                                          : 'Hostel warden';
                                  return Material(
                                    color: const Color(0xD6002929),
                                    borderRadius: BorderRadius.circular(18),
                                    child: ListTile(
                                      onTap: _opening
                                          ? null
                                          : () => _open(contact),
                                      contentPadding:
                                          const EdgeInsets.symmetric(
                                        horizontal: 15,
                                        vertical: 7,
                                      ),
                                      leading: CircleAvatar(
                                        backgroundColor: AppTheme.tealMint
                                            .withOpacity(.14),
                                        child: Icon(
                                          widget.recipientType == 'parent'
                                              ? Icons.person_rounded
                                              : Icons.support_agent_rounded,
                                          color: AppTheme.tealMint,
                                        ),
                                      ),
                                      title: Text(
                                        contact['name']?.toString() ?? 'Contact',
                                        style: GoogleFonts.dmSans(
                                          color: Colors.white,
                                          fontWeight: FontWeight.w800,
                                        ),
                                      ),
                                      subtitle: Text(
                                        subtitle,
                                        style: GoogleFonts.dmSans(
                                          color: const Color(0xFF9FC1BE),
                                          fontSize: 11,
                                        ),
                                      ),
                                      trailing: _opening
                                          ? const SizedBox(
                                              width: 18,
                                              height: 18,
                                              child: CircularProgressIndicator(
                                                strokeWidth: 2,
                                                color: AppTheme.tealMint,
                                              ),
                                            )
                                          : const Icon(
                                              Icons.chevron_right_rounded,
                                              color: AppTheme.tealMint,
                                            ),
                                    ),
                                  );
                                },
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
}

class _StudentChatScreen extends StatefulWidget {
  const _StudentChatScreen({required this.conversationId, required this.hostelName, required this.recipientName, required this.label});
  final int conversationId;
  final String hostelName;
  final String recipientName;
  final String label;
  @override
  State<_StudentChatScreen> createState() => _StudentChatScreenState();
}

class _StudentChatScreenState extends State<_StudentChatScreen> {
  final _body = TextEditingController();
  final _scroll = ScrollController();
  bool _loading = true;
  bool _sending = false;
  String? _error;
  int? _studentUserId;
  List<dynamic> _messages = const [];
  Timer? _refreshTimer;

  @override
  void initState() {
    super.initState();
    _load();
    _refreshTimer = Timer.periodic(const Duration(seconds: 4), (_) => _load(silent: true));
  }

  Future<void> _load({bool silent = false}) async {
    try {
      final user = await AuthStore.getUser();
      final messages = await Api().getConversationMessages(widget.conversationId);
      if (mounted) setState(() {
        _studentUserId = int.tryParse('${user?['id']}');
        _messages = messages;
        _loading = false;
        _error = null;
      });
      if (!silent) _scrollToBottom();
      for (final raw in messages) {
        if (raw is! Map) continue;
        final message = Map<String, dynamic>.from(raw);
        final senderId = int.tryParse('${message['sender_user_id']}');
        final messageId = int.tryParse('${message['id']}');
        if (senderId != _studentUserId && messageId != null && message['read_at'] == null) {
          Api().markConversationMessageRead(messageId).catchError((_) {});
        }
      }
    } catch (e) {
      if (mounted) setState(() { _error = e.toString().replaceFirst('Exception: ', ''); _loading = false; });
    }
  }

  void _scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scroll.hasClients) _scroll.jumpTo(_scroll.position.maxScrollExtent);
    });
  }

  Future<void> _send() async {
    if (_body.text.trim().isEmpty || _sending) return;
    setState(() { _sending = true; _error = null; });
    try {
      await Api().sendConversationMessage(
        conversationId: widget.conversationId,
        body: _body.text,
      );
      _body.clear();
      await _load();
    } catch (e) {
      if (mounted) setState(() => _error = e.toString().replaceFirst('Exception: ', ''));
    } finally {
      if (mounted) setState(() => _sending = false);
    }
  }

  Future<void> _sendVoice(String audioData, String mimeType) async {
    if (_sending) return;
    setState(() { _sending = true; _error = null; });
    try {
      await Api().sendConversationMessage(
        conversationId: widget.conversationId,
        body: 'Voice message',
        audioData: audioData,
        audioMime: mimeType,
      );
      await _load();
    } catch (error) {
      if (mounted) setState(() => _error = error.toString().replaceFirst('Exception: ', ''));
    } finally {
      if (mounted) setState(() => _sending = false);
    }
  }

  Future<void> _sendAttachments(List<ChatUploadFile> files, String caption) async {
    if (_sending || files.isEmpty) return;
    setState(() { _sending = true; _error = null; });
    try {
      final body = caption.trim().isNotEmpty
          ? caption.trim()
          : 'Shared ${files.length} attachment${files.length == 1 ? '' : 's'}';
      final response = await Api().sendConversationMessage(
        conversationId: widget.conversationId,
        body: body,
      );
      final message = Map<String, dynamic>.from(response['message'] as Map);
      final messageId = int.tryParse('${message['id'] ?? ''}');
      if (messageId == null) throw Exception('The message was sent, but its attachments could not be linked.');
      for (final file in files) {
        await Api().uploadConversationMessageAttachment(
          messageId: messageId,
          fileName: file.name,
          contentType: file.mimeType,
          bytes: file.bytes,
        );
      }
      await _load();
    } catch (error) {
      if (mounted) setState(() => _error = error.toString().replaceFirst('Exception: ', ''));
      rethrow;
    } finally {
      if (mounted) setState(() => _sending = false);
    }
  }

  String _messageTime(dynamic raw) {
    final date = DateTime.tryParse(raw?.toString() ?? '')?.toLocal();
    if (date == null) return '';
    final hour = date.hour % 12 == 0 ? 12 : date.hour % 12;
    return '$hour:${date.minute.toString().padLeft(2, '0')} ${date.hour >= 12 ? 'PM' : 'AM'}';
  }

  Future<void> _deleteMessage(Map<String, dynamic> message, String scope) async {
    final id = int.tryParse('${message['id']}');
    if (id == null) return;
    try {
      await Api().deleteConversationMessage(id, scope: scope);
      await _load(silent: true);
    } catch (error) {
      if (mounted) setState(() => _error = error.toString().replaceFirst('Exception: ', ''));
    }
  }

  void _showMessageActions(Map<String, dynamic> message, bool mine) {
    showModalBottomSheet<void>(
      context: context,
      backgroundColor: const Color(0xFF064846),
      builder: (sheetContext) => SafeArea(
        child: Wrap(
          children: [
            ListTile(
              leading: const Icon(Icons.delete_outline_rounded, color: AppTheme.tealMint),
              title: const Text('Delete for me', style: TextStyle(color: Colors.white)),
              onTap: () {
                Navigator.pop(sheetContext);
                _deleteMessage(message, 'me');
              },
            ),
            if (mine)
              ListTile(
                leading: const Icon(Icons.delete_forever_rounded, color: Color(0xFFFF8A80)),
                title: const Text('Delete for everyone', style: TextStyle(color: Colors.white)),
                onTap: () {
                  Navigator.pop(sheetContext);
                  _deleteMessage(message, 'everyone');
                },
              ),
          ],
        ),
      ),
    );
  }

  @override
  void dispose() {
    _refreshTimer?.cancel();
    _body.dispose();
    _scroll.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => ResponsiveShell(
    child: Scaffold(
      backgroundColor: Colors.transparent,
      body: VideoBackground(
        assetPath: 'assets/images/background.mp4',
        overlayOpacity: .22,
        tintColor: AppTheme.tealDeep,
        tintOpacity: .12,
        cardMargin: const EdgeInsets.all(12),
        cardRadius: 30,
        cardColor: const Color(0x88003331),
        child: SafeArea(child: Column(children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(12, 8, 16, 10),
            child: Row(children: [
              IconButton(onPressed: () => Navigator.pop(context), icon: const Icon(Icons.arrow_back_rounded, color: Colors.white), style: IconButton.styleFrom(backgroundColor: const Color(0x33000000), minimumSize: const Size(44, 44))),
              const SizedBox(width: 10),
              Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text(widget.label, style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 18)),
                Text(widget.recipientName, maxLines: 1, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 11)),
              ])),
              IconButton(onPressed: _load, tooltip: 'Refresh messages', icon: const Icon(Icons.refresh_rounded, color: AppTheme.tealMint)),
            ]),
          ),
          if (_error != null) Padding(padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 4), child: Text(_error!, style: const TextStyle(color: Color(0xFFFF9B94)))),
          Expanded(
            child: Center(
              child: SizedBox(
                width: double.infinity,
                child: _loading
                    ? const Center(child: CircularProgressIndicator(color: AppTheme.tealMint))
                    : _messages.isEmpty
                        ? _emptyChat()
                        : _messageList(),
              ),
            ),
          ),
          SafeArea(
            top: false,
            child: ChatComposer(
              sending: _sending,
              onSendText: (text) async {
                _body.text = text;
                await _send();
              },
              onSendVoice: _sendVoice,
              onSendAttachments: _sendAttachments,
            ),
          ),
        ])),
      ),
    ),
  );

  Widget _emptyChat() => Center(
    child: Container(
      margin: const EdgeInsets.all(24),
      padding: const EdgeInsets.all(22),
      decoration: BoxDecoration(
        color: const Color(0xB800292A),
        borderRadius: BorderRadius.circular(22),
        border: Border.all(color: Colors.white.withOpacity(.08)),
      ),
      child: Column(mainAxisSize: MainAxisSize.min, children: [
        const Icon(Icons.chat_bubble_outline_rounded, color: AppTheme.tealMint, size: 34),
        const SizedBox(height: 12),
        Text('Start the conversation', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w800)),
        const SizedBox(height: 6),
        Text('Your messages will appear here.', textAlign: TextAlign.center, style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 12)),
      ]),
    ),
  );

  Widget _messageList() => ListView.builder(
    controller: _scroll,
    padding: const EdgeInsets.fromLTRB(16, 8, 16, 18),
    itemCount: _messages.length,
    itemBuilder: (_, index) {
      final message = Map<String, dynamic>.from(_messages[index] as Map);
      final date = DateTime.tryParse('${message['created_at'] ?? ''}')?.toLocal();
      final previous = index == 0 ? null : DateTime.tryParse('${(_messages[index - 1] as Map)['created_at'] ?? ''}')?.toLocal();
      final showDay = index == 0 || date == null || previous == null || date.year != previous.year || date.month != previous.month || date.day != previous.day;
      final mine = int.tryParse('${message['sender_user_id']}') == _studentUserId;
      final deleted = message['deleted_for_everyone'] == true ||
          message['deleted_for_everyone_at'] != null;
      final body = message['body']?.toString() ?? '';
      return Column(children: [
        if (showDay) _chatDateSeparator(date),
        GestureDetector(
        onLongPress: () => _showMessageActions(message, mine),
        child: Align(
          alignment: mine ? Alignment.centerRight : Alignment.centerLeft,
          child: Container(
          constraints: const BoxConstraints(maxWidth: 310),
          margin: const EdgeInsets.only(bottom: 10),
          padding: const EdgeInsets.fromLTRB(13, 10, 13, 8),
          decoration: BoxDecoration(
            color: mine ? const Color(0xFF0A6965) : const Color(0xD900292A),
            border: Border.all(color: mine ? AppTheme.tealMint.withOpacity(.28) : Colors.white.withOpacity(.08)),
            borderRadius: BorderRadius.only(
              topLeft: const Radius.circular(17),
              topRight: const Radius.circular(17),
              bottomLeft: Radius.circular(mine ? 17 : 5),
              bottomRight: Radius.circular(mine ? 5 : 17),
            ),
          ),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            if (!mine) ...[
              Text('${message['sender_name'] ?? 'Hostel member'}', style: GoogleFonts.dmSans(color: AppTheme.tealMint, fontSize: 10, fontWeight: FontWeight.w800)),
              const SizedBox(height: 4),
            ],
            if (!deleted && message['audio_data'] != null)
              VoiceMessageBubble(audioData: '${message['audio_data']}', mimeType: '${message['audio_mime'] ?? 'audio/webm'}'),
            if (deleted || message['audio_data'] == null || body != 'Voice message')
              Text(
                deleted ? 'This message was deleted' : body,
                style: GoogleFonts.dmSans(
                  color: deleted ? Colors.white60 : Colors.white,
                  fontSize: 13,
                  height: 1.4,
                  fontStyle: deleted ? FontStyle.italic : FontStyle.normal,
                ),
              ),
            if (!deleted)
              for (final raw in (message['attachments'] as List? ?? const []))
                if (raw is Map) ChatAttachmentView(attachment: Map<String, dynamic>.from(raw), hostelChat: false, darkSurface: true),
            Align(
              alignment: Alignment.centerRight,
              child: Padding(
                padding: const EdgeInsets.only(top: 5),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text(_messageTime(message['created_at']), style: GoogleFonts.dmSans(color: Colors.white54, fontSize: 9)),
                    if (mine) ...[
                      const SizedBox(width: 4),
                      Icon(
                        message['read_at'] == null
                            ? Icons.done_rounded
                            : Icons.done_all_rounded,
                        size: 14,
                        color: message['read_at'] == null
                            ? Colors.white54
                            : AppTheme.tealMint,
                      ),
                    ],
                  ],
                ),
              ),
            ),
          ]),
        ),
        ),
      )]);
    },
  );

  Widget _chatDateSeparator(DateTime? date) {
    final now = DateTime.now(), today = DateTime(now.year, now.month, now.day);
    final day = date == null ? null : DateTime(date.year, date.month, date.day);
    final label = day == null ? 'Messages' : day == today ? 'Today' : day == today.subtract(const Duration(days: 1)) ? 'Yesterday' : '${day.day} ${_monthName(day.month)} ${day.year}';
    return Padding(padding: const EdgeInsets.symmetric(vertical: 12), child: Center(child: DecoratedBox(decoration: BoxDecoration(color: Colors.black.withOpacity(.28), borderRadius: BorderRadius.circular(12)), child: Padding(padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 5), child: Text(label, style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 9, fontWeight: FontWeight.w700))))));
  }

  String _monthName(int month) => const ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][month - 1];
}
