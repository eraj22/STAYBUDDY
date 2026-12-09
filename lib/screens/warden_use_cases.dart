import 'dart:math' as math;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:pdf/widgets.dart' as pw;
import 'package:printing/printing.dart';

import '../api.dart';
import '../theme.dart';
import '../utils/currency.dart';
import '../widgets/responsive_shell.dart';
import '../widgets/video_background.dart';
import '../widgets/chat_composer.dart';
import 'warden_features/warden_empty_beds_view.dart';
import '../widgets/web_centered.dart';
import '../widgets/day_picker_bar.dart';
import '../widgets/cnic_upload.dart';
import 'student_features/guardians_screen.dart';

// =============================================================================
// THEME
// =============================================================================

final Color _teal = AppTheme.teal;
final Color _mint = AppTheme.tealMint;

const Color _glass = Color(0xD909292B);
const Color _orange = Color(0xFFF2A33A);
const Color _red = Color(0xFFE25A5A);
const Color _green = Color(0xFF54C49A);
const Color _purple = Color(0xFF9862D9);

String _allocationDetail({dynamic floor, dynamic room, dynamic bed}) {
  String labelledValue(String label, dynamic value, {bool isFloor = false}) {
    final text = value?.toString().trim();
    if (text == null || text.isEmpty || text == 'null') return '$label —';

    final lowercase = text.toLowerCase();
    if (lowercase.startsWith('${label.toLowerCase()} ') ||
        (isFloor && lowercase.contains('floor'))) {
      return text;
    }
    return '$label $text';
  }

  return '${labelledValue('Floor', floor, isFloor: true)} · '
      '${labelledValue('Room', room)} · '
      '${labelledValue('Bed', bed)}';
}

// =============================================================================
// SHARED WARDEN COMPLAINT STORE
// =============================================================================

class _WardenComplaintStore {
  static final List<Map<String, dynamic>> complaints = [
    {
      'id': 1,
      'student': 'Hira Khan',
      'room': '301',
      'title': 'Fan not working',
      'category': 'Maintenance',
      'subcategory': 'Electrical',
      'priority': 'High',
      'status': 'Pending',
      'suggestion':
          'Assign a technician to inspect the fan and repair or replace faulty electrical parts.',
    },
    {
      'id': 2,
      'student': 'Areeba Fatima',
      'room': '105',
      'title': 'WiFi not connecting',
      'category': 'Internet',
      'subcategory': 'Connectivity',
      'priority': 'High',
      'status': 'Pending',
      'suggestion':
          'Restart the router and inspect network connectivity near Room 105.',
    },
    {
      'id': 3,
      'student': 'Laiba Noor',
      'room': '203',
      'title': 'Washroom tap leaking',
      'category': 'Maintenance',
      'subcategory': 'Plumbing',
      'priority': 'Medium',
      'status': 'Pending',
      'suggestion':
          'Inspect the tap and replace the damaged washer or fitting.',
    },
    {
      'id': 4,
      'student': 'Sara Ali',
      'room': '110',
      'title': 'Broken cupboard lock',
      'category': 'Maintenance',
      'subcategory': 'Furniture',
      'priority': 'Low',
      'status': 'Resolved',
      'suggestion': 'Replace or repair the cupboard lock.',
    },
  ];

  static void addComplaint(Map<String, dynamic> complaint) {
    complaints.insert(0, complaint);
  }
}

// =============================================================================
// COMMON WARDEN PAGE
// =============================================================================

class _WardenPage extends StatelessWidget {
  final String title;
  final String hostelName;
  final Widget child;
  final Widget? floatingActionButton;
  final FloatingActionButtonLocation? floatingActionButtonLocation;

  /// Web view only: width of the centred page column (parent portal style).
  /// Null keeps the page full width (used by the two-pane chat).
  final double? webMaxWidth;

  const _WardenPage({
    required this.title,
    required this.hostelName,
    required this.child,
    this.floatingActionButton,
    this.floatingActionButtonLocation,
    this.webMaxWidth = WebCentered.page,
  });

  @override
  Widget build(BuildContext context) {
    return ResponsiveShell(
      child: Scaffold(
        backgroundColor: Colors.transparent,
        resizeToAvoidBottomInset: true,
        floatingActionButton: floatingActionButton,
        floatingActionButtonLocation: floatingActionButtonLocation,
        body: VideoBackground(
          assetPath: 'assets/images/background.mp4',
          overlayOpacity: 0.58,
          cardMargin: const EdgeInsets.all(14),
          cardRadius: 32,
          webMaxWidth: webMaxWidth,
          child: SafeArea(
            child: Column(
              children: [
                _TopBar(title: title, hostelName: hostelName),
                Expanded(child: child),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

// =============================================================================
// TOP BAR
// =============================================================================

class _TopBar extends StatelessWidget {
  final String title;
  final String hostelName;

  const _TopBar({required this.title, required this.hostelName});

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 12, 16, 14),
      child: Row(
        children: [
          InkWell(
            onTap: () => Navigator.maybePop(context),
            borderRadius: BorderRadius.circular(50),
            child: Container(
              width: 42,
              height: 42,
              decoration: BoxDecoration(
                color: Colors.black.withOpacity(0.28),
                shape: BoxShape.circle,
                border: Border.all(color: Colors.white.withOpacity(0.16)),
              ),
              child: const Icon(
                Icons.arrow_back_rounded,
                color: Colors.white,
                size: 20,
              ),
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  title,
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 18,
                    fontWeight: FontWeight.w800,
                  ),
                ),
                const SizedBox(height: 2),
                Text(
                  hostelName,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.dmSans(
                    color: Colors.white.withOpacity(0.58),
                    fontSize: 10,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

// =============================================================================
// COMMON COMPONENTS
// =============================================================================

class _GlassCard extends StatelessWidget {
  final Widget child;
  final EdgeInsetsGeometry padding;
  final Color? borderColor;

  const _GlassCard({
    required this.child,
    this.padding = const EdgeInsets.all(15),
    this.borderColor,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      padding: padding,
      decoration: BoxDecoration(
        color: _glass,
        borderRadius: BorderRadius.circular(20),
        border: Border.all(
          color: borderColor ?? Colors.white.withOpacity(0.11),
        ),
      ),
      child: child,
    );
  }
}

class _PrimaryButton extends StatelessWidget {
  final String text;
  final IconData icon;
  final VoidCallback? onPressed;
  final bool loading;

  const _PrimaryButton({
    required this.text,
    required this.icon,
    required this.onPressed,
    this.loading = false,
  });

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: double.infinity,
      height: 50,
      child: ElevatedButton(
        onPressed: loading ? null : onPressed,
        style: ElevatedButton.styleFrom(
          backgroundColor: _teal,
          disabledBackgroundColor: _teal.withOpacity(0.45),
          foregroundColor: Colors.white,
          elevation: 0,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(16),
          ),
        ),
        child: loading
            ? const SizedBox(
                width: 20,
                height: 20,
                child: CircularProgressIndicator(
                  strokeWidth: 2,
                  color: Colors.white,
                ),
              )
            : Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  Icon(icon, size: 18),
                  const SizedBox(width: 8),
                  Flexible(
                    child: Text(
                      text,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(fontWeight: FontWeight.w700),
                    ),
                  ),
                ],
              ),
      ),
    );
  }
}

// =============================================================================
// MOBILE-INTERNAL TOAST
// =============================================================================

void _mobileToast(BuildContext context, String message, {bool error = false}) {
  final overlay = Overlay.maybeOf(context, rootOverlay: false);

  final scaffold = Scaffold.maybeOf(context);

  if (overlay == null || scaffold == null) {
    return;
  }

  late final OverlayEntry entry;

  entry = OverlayEntry(
    builder: (overlayContext) {
      return Positioned(
        left: 16,
        right: 16,
        bottom: 20,
        child: IgnorePointer(
          child: Material(
            color: Colors.transparent,
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
              decoration: BoxDecoration(
                color: error ? const Color(0xFF9D3131) : _teal,
                borderRadius: BorderRadius.circular(15),
                border: Border.all(color: Colors.white.withOpacity(0.10)),
                boxShadow: [
                  BoxShadow(
                    color: Colors.black.withOpacity(0.25),
                    blurRadius: 16,
                    offset: const Offset(0, 6),
                  ),
                ],
              ),
              child: Row(
                children: [
                  Icon(
                    error
                        ? Icons.error_outline_rounded
                        : Icons.check_circle_outline_rounded,
                    color: Colors.white,
                    size: 18,
                  ),
                  const SizedBox(width: 9),
                  Expanded(
                    child: Text(
                      message,
                      style: GoogleFonts.dmSans(
                        color: Colors.white,
                        fontSize: 11,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      );
    },
  );

  overlay.insert(entry);

  Future.delayed(const Duration(seconds: 2), () {
    if (entry.mounted) {
      entry.remove();
    }
  });
}

// =============================================================================
// INPUT DECORATION
// =============================================================================

InputDecoration _inputDecoration(String hint, {IconData? icon}) {
  return InputDecoration(
    hintText: hint,
    hintStyle: GoogleFonts.dmSans(
      color: Colors.white.withOpacity(0.42),
      fontSize: 10,
    ),
    prefixIcon: icon == null
        ? null
        : Icon(icon, size: 18, color: Colors.white.withOpacity(0.55)),
    filled: true,
    fillColor: Colors.black.withOpacity(0.30),
    contentPadding: const EdgeInsets.symmetric(horizontal: 14, vertical: 15),
    border: OutlineInputBorder(
      borderRadius: BorderRadius.circular(15),
      borderSide: BorderSide(color: Colors.white.withOpacity(0.10)),
    ),
    enabledBorder: OutlineInputBorder(
      borderRadius: BorderRadius.circular(15),
      borderSide: BorderSide(color: Colors.white.withOpacity(0.10)),
    ),
    focusedBorder: OutlineInputBorder(
      borderRadius: BorderRadius.circular(15),
      borderSide: BorderSide(color: _teal, width: 1.2),
    ),
  );
}

// =============================================================================
// 1. NORMAL COMPLAINTS
// =============================================================================

class WardenComplaintsScreen extends StatefulWidget {
  final String hostelName;

  const WardenComplaintsScreen({super.key, required this.hostelName});

  @override
  State<WardenComplaintsScreen> createState() => _WardenComplaintsScreenState();
}

class _WardenComplaintsScreenState extends State<WardenComplaintsScreen> {
  String _tab = 'All';
  bool _loading = true;
  String? _error;
  List<Map<String, dynamic>> _complaints = [];

  @override
  void initState() {
    super.initState();
    _loadComplaints();
  }

  String _displayStatus(dynamic value) {
    switch ((value ?? '').toString().toLowerCase()) {
      case 'open':
        return 'Pending';
      case 'in_progress':
        return 'In Progress';
      case 'resolved':
        return 'Resolved';
      case 'closed':
        return 'Closed';
      default:
        return (value ?? 'Pending').toString();
    }
  }

  String _displayPriority(Map<String, dynamic> item) {
    final raw = (item['priority'] ?? item['severity'] ?? 'medium')
        .toString()
        .toLowerCase();
    if (raw == 'urgent') return 'Urgent';
    if (raw == 'high') return 'High';
    if (raw == 'low') return 'Low';
    return 'Medium';
  }

  Map<String, dynamic> _normalize(Map<String, dynamic> raw) {
    final isAnonymous = raw['is_anonymous'] == true ||
        raw['is_anonymous']?.toString().toLowerCase() == 'true';
    return {
      ...raw,
      'is_anonymous': isAnonymous,
      'student': isAnonymous ? 'Anonymous resident' : (raw['student_name'] ?? 'Resident'),
      'room': isAnonymous ? null : (raw['room_number'] ?? raw['room'] ?? '-'),
      'floor': isAnonymous ? null : (raw['floor_label'] ?? raw['floor'] ?? raw['floor_number']),
      'bed': isAnonymous ? null : (raw['bed_number'] ?? raw['bed']),
      'title': raw['description'] ?? raw['title'] ?? 'Complaint',
      'category': raw['category'] ?? 'Other',
      'subcategory': raw['subcategory'] ?? 'General',
      'priority': _displayPriority(raw),
      'status': _displayStatus(raw['status']),
      'suggestion':
          raw['suggestion'] ??
          'Review this complaint and take the appropriate hostel action.',
    };
  }

  Future<void> _loadComplaints() async {
    if (mounted) {
      setState(() {
        _loading = true;
        _error = null;
      });
    }

    try {
      final rows = await Api().getWardenComplaints();
      final mapped = rows
          .whereType<Map>()
          .map((e) => _normalize(Map<String, dynamic>.from(e)))
          .toList();

      if (!mounted) return;
      setState(() {
        _complaints = mapped;
        _loading = false;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _loading = false;
        _error = e.toString().replaceFirst('Exception: ', '');
      });
    }
  }

  List<Map<String, dynamic>> get _visibleComplaints {
    if (_tab == 'Pending') {
      return _complaints.where((item) => item['status'] == 'Pending').toList();
    }
    if (_tab == 'Resolved') {
      return _complaints.where((item) => item['status'] == 'Resolved').toList();
    }
    return List<Map<String, dynamic>>.from(_complaints);
  }

  Future<void> _accept(Map<String, dynamic> complaint) async {
    await _changeStatus(
      complaint,
      status: 'in_progress',
      successMessage: 'Complaint accepted and marked in progress.',
    );
  }

  Future<void> _resolve(Map<String, dynamic> complaint) async {
    await _changeStatus(
      complaint,
      status: 'resolved',
      successMessage: 'Complaint resolved successfully.',
      safeResolutionSummary:
          'Complaint reviewed and resolved by the assigned warden.',
      actionsTaken:
          'The warden reviewed the complaint and completed the required action.',
    );
  }

  Future<void> _changeStatus(
    Map<String, dynamic> complaint, {
    required String status,
    required String successMessage,
    String? safeResolutionSummary,
    String? actionsTaken,
  }) async {
    final id = int.tryParse('${complaint['id']}');
    if (id == null) {
      _mobileToast(context, 'Invalid complaint ID.', error: true);
      return;
    }

    try {
      await Api().updateWardenComplaint(
        complaintId: id,
        status: status,
        safeResolutionSummary: safeResolutionSummary,
        actionsTaken: actionsTaken,
      );
      await _loadComplaints();
      if (!mounted) return;
      _mobileToast(context, successMessage);
    } catch (e) {
      if (!mounted) return;
      _mobileToast(
        context,
        e.toString().replaceFirst('Exception: ', ''),
        error: true,
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    return _WardenPage(
      title: 'Complaints',
      hostelName: widget.hostelName,
      child: RefreshIndicator(
        onRefresh: _loadComplaints,
        child: SingleChildScrollView(
          physics: const AlwaysScrollableScrollPhysics(
            parent: BouncingScrollPhysics(),
          ),
          padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
          child: Column(
            children: [
              _complaintStats(),
              const SizedBox(height: 14),
              Row(
                children: [
                  Expanded(child: _filterButton('All')),
                  const SizedBox(width: 7),
                  Expanded(child: _filterButton('Pending')),
                  const SizedBox(width: 7),
                  Expanded(child: _filterButton('Resolved')),
                ],
              ),
              const SizedBox(height: 14),
              if (_loading)
                const Padding(
                  padding: EdgeInsets.symmetric(vertical: 42),
                  child: CircularProgressIndicator(),
                )
              else if (_error != null)
                _GlassCard(
                  child: Column(
                    children: [
                      const Icon(Icons.cloud_off_rounded, color: _red),
                      const SizedBox(height: 8),
                      Text(
                        _error!,
                        textAlign: TextAlign.center,
                        style: GoogleFonts.dmSans(
                          color: Colors.white.withOpacity(0.72),
                          fontSize: 9,
                        ),
                      ),
                      const SizedBox(height: 10),
                      TextButton(
                        onPressed: _loadComplaints,
                        child: const Text('Retry'),
                      ),
                    ],
                  ),
                )
              else if (_visibleComplaints.isEmpty)
                _emptyMessage(
                  _tab == 'All' ? 'No complaints' : 'No $_tab complaints',
                )
              else
                ..._visibleComplaints.map(_complaintCard),
            ],
          ),
        ),
      ),
    );
  }

  Widget _complaintStats() {
    final pending = _complaints.where((e) => e['status'] == 'Pending').length;
    final resolved = _complaints.where((e) => e['status'] == 'Resolved').length;
    return _GlassCard(
      child: Row(
        children: [
          _stat('${_complaints.length}', 'Total', Colors.white),
          _stat('$pending', 'Pending', _orange),
          _stat('$resolved', 'Resolved', _mint),
        ],
      ),
    );
  }

  Widget _stat(String value, String label, Color color) {
    return Expanded(
      child: Column(
        children: [
          Text(
            value,
            style: GoogleFonts.dmSans(
              color: color,
              fontSize: 18,
              fontWeight: FontWeight.w800,
            ),
          ),
          const SizedBox(height: 2),
          Text(
            label,
            style: GoogleFonts.dmSans(
              color: Colors.white.withOpacity(0.5),
              fontSize: 8,
            ),
          ),
        ],
      ),
    );
  }

  Widget _filterButton(String title) {
    final selected = _tab == title;
    return InkWell(
      onTap: () => setState(() => _tab = title),
      borderRadius: BorderRadius.circular(12),
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 180),
        height: 38,
        decoration: BoxDecoration(
          color: selected
              ? _teal.withOpacity(0.26)
              : Colors.black.withOpacity(0.20),
          borderRadius: BorderRadius.circular(12),
          border: Border.all(
            color: selected
                ? _mint.withOpacity(0.42)
                : Colors.white.withOpacity(0.08),
          ),
        ),
        child: Center(
          child: Text(
            title,
            style: GoogleFonts.dmSans(
              color: selected ? _mint : Colors.white.withOpacity(0.66),
              fontSize: 9,
              fontWeight: FontWeight.w700,
            ),
          ),
        ),
      ),
    );
  }

  Widget _complaintCard(Map<String, dynamic> complaint) {
    final status = complaint['status']?.toString() ?? 'Pending';
    final resolved = status == 'Resolved';
    final closed = status == 'Closed';
    final inProgress = status == 'In Progress';

    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: _GlassCard(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Container(
                  width: 44,
                  height: 44,
                  decoration: BoxDecoration(
                    color: _teal.withOpacity(0.15),
                    borderRadius: BorderRadius.circular(13),
                  ),
                  child: Icon(
                    resolved
                        ? Icons.check_circle_outline_rounded
                        : closed
                        ? Icons.cancel_outlined
                        : inProgress
                        ? Icons.build_circle_outlined
                        : Icons.warning_amber_rounded,
                    color: resolved
                        ? _mint
                        : closed
                        ? _red
                        : inProgress
                        ? _teal
                        : _orange,
                  ),
                ),
                const SizedBox(width: 11),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        complaint['title']?.toString() ?? 'Complaint',
                        style: GoogleFonts.dmSans(
                          color: Colors.white,
                          fontWeight: FontWeight.w800,
                          fontSize: 11,
                        ),
                      ),
                      const SizedBox(height: 3),
                      Text(
                        complaint['is_anonymous'] == true
                            ? 'Submitted anonymously · identity details withheld'
                            : '${complaint['student'] ?? 'Resident'} · ${_allocationDetail(floor: complaint['floor'], room: complaint['room'], bed: complaint['bed'])}',
                        style: GoogleFonts.dmSans(
                          color: Colors.white.withOpacity(0.5),
                          fontSize: 9,
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(width: 5),
                _statusChip(status),
              ],
            ),
            const SizedBox(height: 12),
            Wrap(
              spacing: 7,
              runSpacing: 7,
              children: [
                _tinyChip('${complaint['category'] ?? 'Other'}'),
                _tinyChip(complaint['subcategory']?.toString() ?? 'General'),
                _tinyChip(complaint['priority']?.toString() ?? 'Medium'),
              ],
            ),
            const SizedBox(height: 12),
            Container(
              width: double.infinity,
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: _teal.withOpacity(0.09),
                borderRadius: BorderRadius.circular(14),
              ),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Icon(Icons.tips_and_updates_outlined, color: _mint, size: 17),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      complaint['suggestion']?.toString() ??
                          'Review the complaint and take suitable action.',
                      style: GoogleFonts.dmSans(
                        color: Colors.white.withOpacity(0.75),
                        fontSize: 9,
                        height: 1.45,
                      ),
                    ),
                  ),
                ],
              ),
            ),
            if (status == 'Pending') ...[
              const SizedBox(height: 12),
              SizedBox(
                width: double.infinity,
                child: ElevatedButton(
                  onPressed: () => _accept(complaint),
                  style: ElevatedButton.styleFrom(
                    backgroundColor: _teal,
                    foregroundColor: Colors.white,
                    elevation: 0,
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(13),
                    ),
                  ),
                  child: const Text('Accept'),
                ),
              ),
            ] else if (status == 'In Progress') ...[
              const SizedBox(height: 12),
              // Round 19: smaller, centred Resolve button.
              Center(child: SizedBox(
                width: 220,
                child: ElevatedButton(
                  onPressed: () => _resolve(complaint),
                  style: ElevatedButton.styleFrom(
                    backgroundColor: _teal,
                    foregroundColor: Colors.white,
                    elevation: 0,
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(13),
                    ),
                  ),
                  child: const Text('Resolve'),
                ),
              )),
            ],
          ],
        ),
      ),
    );
  }

  Widget _tinyChip(String text) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 5),
      decoration: BoxDecoration(
        color: _teal.withOpacity(0.13),
        borderRadius: BorderRadius.circular(10),
      ),
      child: Text(
        text,
        style: GoogleFonts.dmSans(
          color: _mint,
          fontSize: 8,
          fontWeight: FontWeight.w700,
        ),
      ),
    );
  }

  Widget _statusChip(String text) {
    Color color = _orange;
    if (text == 'Resolved') {
      color = _green;
    } else if (text == 'Closed') {
      color = _red;
    } else if (text == 'In Progress') {
      color = _teal;
    }

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 5),
      decoration: BoxDecoration(
        color: color.withOpacity(0.15),
        borderRadius: BorderRadius.circular(10),
      ),
      child: Text(
        text,
        style: GoogleFonts.dmSans(
          color: color,
          fontSize: 8,
          fontWeight: FontWeight.w800,
        ),
      ),
    );
  }
}

// =============================================================================
// AI COMPLAINT ANALYSIS
// =============================================================================

class WardenAiComplaintScreen extends StatefulWidget {
  final String hostelName;

  const WardenAiComplaintScreen({super.key, required this.hostelName});

  @override
  State<WardenAiComplaintScreen> createState() =>
      _WardenAiComplaintScreenState();
}

class _WardenAiComplaintScreenState extends State<WardenAiComplaintScreen> {
  final _studentCtrl = TextEditingController();

  final _roomCtrl = TextEditingController();

  final _complaintCtrl = TextEditingController();
  List<Map<String, dynamic>> _students = [];
  int? _selectedStudentId;
  String? _selectedFloor;
  String? _selectedRoom;
  String? _selectedBed;
  bool _loadingStudents = true;

  bool _analyzing = false;
  bool _analysisReady = false;

  String _category = 'Maintenance';
  String _subcategory = 'Electrical';
  String _priority = 'High';
  String _suggestion =
      'Assign maintenance staff to inspect the issue and repair or replace the faulty electrical component.';
  bool _requiresHumanReview = false;
  double? _confidence;
  String _analysisSource = '';

  @override
  void initState() {
    super.initState();
    _loadStudents();
  }

  Future<void> _loadStudents() async {
    try {
      final rows = await Api().getWardenStudents();
      if (!mounted) return;
      setState(() {
        _students = rows
            .whereType<Map>()
            .map((row) => Map<String, dynamic>.from(row))
            .where((student) => student['id'] != null)
            .toList();
        _loadingStudents = false;
      });
    } catch (_) {
      if (mounted) setState(() => _loadingStudents = false);
    }
  }

  @override
  void dispose() {
    _studentCtrl.dispose();
    _roomCtrl.dispose();
    _complaintCtrl.dispose();
    super.dispose();
  }

  Future<void> _analyze() async {
    final text = _complaintCtrl.text.trim();

    if (text.isEmpty || _selectedStudentId == null) {
      _mobileToast(
        context,
        'Select a resident and describe the complaint first.',
        error: true,
      );
      return;
    }

    if (!_isEnglishComplaint(text)) {
      _mobileToast(
        context,
        'Please describe the complaint in English only.',
        error: true,
      );
      return;
    }

    setState(() {
      _analyzing = true;
      _analysisReady = false;
    });

    try {
      final result = await Api().analyzeWardenComplaint(description: text);
      if (!mounted) return;
      final priority = result['priority']?.toString().trim() ?? 'Medium';
      setState(() {
        _category = result['category']?.toString().trim() ?? 'Other';
        _subcategory = result['subcategory']?.toString().trim() ?? 'General';
        _priority = priority.isEmpty ? 'Medium' : priority;
        _suggestion = result['suggestion']?.toString().trim() ?? 'No suggested action was returned by the trained model.';
        _requiresHumanReview = result['requires_human_review'] == true;
        _confidence = double.tryParse('${result['confidence'] ?? ''}');
        _analysisSource = result['source']?.toString() ?? '';
        _analyzing = false;
        _analysisReady = true;
      });
    } catch (error) {
      if (!mounted) return;
      setState(() => _analyzing = false);
      _mobileToast(context, error.toString().replaceFirst('Exception: ', ''), error: true);
    }
  }

  bool _isEnglishComplaint(String text) {
    if (RegExp(r'[^\x00-\x7F]').hasMatch(text)) return false;
    return !RegExp(
      r'\b(meny|mujhe|mera|meri|mein|larki|larkiyan|larkiy|nahi|nhi|hai|hain|raha|rahi|karna|karty|karti|dekha|dekhi|khana|pani|bijli|safai|shor|dhamki|chori|kiraya)\b',
      caseSensitive: false,
    ).hasMatch(text);
  }

  Future<void> _addToComplaints() async {
    if (!_analysisReady) {
      return;
    }

    final complaintText = _complaintCtrl.text.trim();

    if (_selectedStudentId == null || complaintText.isEmpty) {
      _mobileToast(
        context,
        'Select a resident and enter a complaint first.',
        error: true,
      );
      return;
    }
    try {
      await Api().createWardenComplaint(
        studentId: _selectedStudentId!,
        category: _category,
        severity: _priority,
        description: complaintText,
      );
      final newComplaint = <String, dynamic>{
        'id': DateTime.now().millisecondsSinceEpoch,
        'student': _studentCtrl.text.trim().isEmpty
            ? 'Resident'
            : _studentCtrl.text.trim(),
        'room': _roomCtrl.text.trim().isEmpty ? '-' : _roomCtrl.text.trim(),
        'title': complaintText,
        'category': _category,
        'subcategory': _subcategory,
        'priority': _priority,
        'status': 'Pending',
        'suggestion': _suggestion,
      };

      _WardenComplaintStore.addComplaint(newComplaint);

      _studentCtrl.clear();
      _roomCtrl.clear();
      _complaintCtrl.clear();

      setState(() {
        _analysisReady = false;
        _selectedStudentId = null;
        _selectedFloor = null;
        _selectedRoom = null;
        _selectedBed = null;
      });

      _mobileToast(context, 'Complaint saved to complaints list.');
    } catch (error) {
      if (mounted)
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
    }
  }

  void _openComplaintsList() {
    Navigator.push(
      context,
      MaterialPageRoute(
        builder: (_) => WardenComplaintsScreen(hostelName: widget.hostelName),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return _WardenPage(
      title: 'AI Complaint Analysis',
      hostelName: widget.hostelName,
      child: SingleChildScrollView(
        physics: const BouncingScrollPhysics(),
        padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
        child: Column(
          children: [
            _GlassCard(
              borderColor: _mint.withOpacity(0.35),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Icon(Icons.auto_awesome_rounded, color: _mint, size: 20),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      'AI categorizes the complaint, determines priority and recommends a suitable action in one analysis.',
                      style: GoogleFonts.dmSans(
                        color: Colors.white.withOpacity(0.75),
                        fontSize: 10,
                        height: 1.5,
                      ),
                    ),
                  ),
                ],
              ),
            ),

            const SizedBox(height: 14),

            DropdownButtonFormField<int>(
              value: _selectedStudentId,
              isExpanded: true,
              dropdownColor: const Color(0xFF07393C),
              style: GoogleFonts.dmSans(color: Colors.white),
              hint: Text(
                'Select resident',
                style: GoogleFonts.dmSans(color: Colors.white.withOpacity(0.8)),
              ),
              iconEnabledColor: Colors.white,
              decoration: _inputDecoration(
                _loadingStudents ? 'Loading residents...' : 'Select resident',
                icon: Icons.person_outline_rounded,
              ),
              items: _students
                  .map(
                    (student) => DropdownMenuItem<int>(
                      value: int.parse(student['id'].toString()),
                      child: Text(
                        student['name'].toString(),
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                  )
                  .toList(),
              onChanged: _loadingStudents
                  ? null
                  : (id) {
                      final student = _students.firstWhere(
                        (item) => int.tryParse(item['id'].toString()) == id,
                      );
                      setState(() {
                        _selectedStudentId = id;
                        _studentCtrl.text = student['name'].toString();
                        _roomCtrl.text =
                            student['room_number']?.toString() ?? '';
                        _selectedFloor = student['floor_label']?.toString();
                        _selectedRoom = student['room_number']?.toString();
                        _selectedBed = student['bed_number']?.toString();
                      });
                    },
            ),

            const SizedBox(height: 9),

            DropdownButtonFormField<String>(
              value: _selectedFloor,
              isExpanded: true,
              dropdownColor: const Color(0xFF07393C),
              style: GoogleFonts.dmSans(color: Colors.white),
              hint: Text(
                'Floor number',
                style: GoogleFonts.dmSans(color: Colors.white.withOpacity(0.8)),
              ),
              iconEnabledColor: Colors.white,
              decoration: _inputDecoration(
                'Floor number',
                icon: Icons.layers_outlined,
              ),
              items: _students
                  .map((student) => student['floor_label']?.toString())
                  .whereType<String>()
                  .toSet()
                  .map(
                    (floor) => DropdownMenuItem(
                      value: floor,
                      child: Text('Floor $floor'),
                    ),
                  )
                  .toList(),
              onChanged: (floor) => setState(() {
                _selectedFloor = floor;
                _selectedRoom = null;
                _selectedBed = null;
              }),
            ),

            const SizedBox(height: 9),

            DropdownButtonFormField<String>(
              value: _selectedRoom,
              isExpanded: true,
              dropdownColor: const Color(0xFF07393C),
              style: GoogleFonts.dmSans(color: Colors.white),
              hint: Text(
                'Room number',
                style: GoogleFonts.dmSans(color: Colors.white.withOpacity(0.8)),
              ),
              iconEnabledColor: Colors.white,
              decoration: _inputDecoration(
                'Room number',
                icon: Icons.meeting_room_outlined,
              ),
              items: _students
                  .where(
                    (student) =>
                        _selectedFloor == null ||
                        student['floor_label']?.toString() == _selectedFloor,
                  )
                  .map((student) => student['room_number']?.toString())
                  .whereType<String>()
                  .toSet()
                  .map(
                    (room) => DropdownMenuItem(
                      value: room,
                      child: Text('Room $room'),
                    ),
                  )
                  .toList(),
              onChanged: (room) => setState(() {
                _selectedRoom = room;
                _selectedBed = null;
                _roomCtrl.text = room ?? '';
              }),
            ),

            const SizedBox(height: 9),

            DropdownButtonFormField<String>(
              value: _selectedBed,
              isExpanded: true,
              dropdownColor: const Color(0xFF07393C),
              style: GoogleFonts.dmSans(color: Colors.white),
              hint: Text(
                'Bed number',
                style: GoogleFonts.dmSans(color: Colors.white.withOpacity(0.8)),
              ),
              iconEnabledColor: Colors.white,
              decoration: _inputDecoration(
                'Bed number',
                icon: Icons.bed_outlined,
              ),
              items: _students
                  .where(
                    (student) =>
                        (_selectedFloor == null ||
                            student['floor_label']?.toString() ==
                                _selectedFloor) &&
                        (_selectedRoom == null ||
                            student['room_number']?.toString() ==
                                _selectedRoom),
                  )
                  .map((student) => student['bed_number']?.toString())
                  .whereType<String>()
                  .toSet()
                  .map(
                    (bed) =>
                        DropdownMenuItem(value: bed, child: Text('Bed $bed')),
                  )
                  .toList(),
              onChanged: (bed) {
                final matches = _students
                    .where(
                      (item) =>
                          item['floor_label']?.toString() == _selectedFloor &&
                          item['room_number']?.toString() == _selectedRoom &&
                          item['bed_number']?.toString() == bed,
                    )
                    .toList();
                final student = matches.isEmpty ? null : matches.first;
                setState(() {
                  _selectedBed = bed;
                  if (student != null) {
                    _selectedStudentId = int.tryParse(student['id'].toString());
                    _studentCtrl.text = student['name'].toString();
                  }
                });
              },
            ),

            const SizedBox(height: 10),

            _aiInput(
              controller: _complaintCtrl,
              hint: 'Describe the complaint in English...',
              icon: Icons.report_problem_outlined,
              maxLines: 5,
            ),

            const SizedBox(height: 14),

            _PrimaryButton(
              text: 'Analyze Complaint',
              icon: Icons.auto_awesome_rounded,
              loading: _analyzing,
              onPressed: _analyze,
            ),

            if (_analysisReady) ...[
              const SizedBox(height: 16),
              _buildAnalysisResult(),
            ],
          ],
        ),
      ),
    );
  }

  Widget _aiInput({
    required TextEditingController controller,
    required String hint,
    required IconData icon,
    int maxLines = 1,
  }) {
    return TextField(
      controller: controller,
      maxLines: maxLines,
      style: GoogleFonts.dmSans(color: Colors.white, fontSize: 11),
      decoration: _inputDecoration(hint, icon: icon),
    );
  }

  Widget _buildAnalysisResult() {
    final priorityColor = _priority == 'Urgent' || _priority == 'High'
        ? _red
        : _priority == 'Medium'
        ? _orange
        : _green;

    return _GlassCard(
      borderColor: _mint.withOpacity(0.45),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Icon(Icons.auto_awesome_rounded, color: _mint, size: 19),
              const SizedBox(width: 8),

              Expanded(
                child: Text(
                  'AI Analysis Result',
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 12,
                    fontWeight: FontWeight.w800,
                  ),
                ),
              ),

              Container(
                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 5),
                decoration: BoxDecoration(
                  color: priorityColor.withOpacity(0.15),
                  borderRadius: BorderRadius.circular(10),
                ),
                child: Text(
                  _priority,
                  style: GoogleFonts.dmSans(
                    color: priorityColor,
                    fontSize: 8,
                    fontWeight: FontWeight.w800,
                  ),
                ),
              ),
            ],
          ),

          const SizedBox(height: 14),

          Wrap(
            spacing: 7,
            runSpacing: 7,
            children: [
              _resultChip('Category', _category),
              _resultChip('Subcategory', _subcategory),
            ],
          ),

          const SizedBox(height: 14),

          if (_requiresHumanReview)
            Container(
              width: double.infinity,
              margin: const EdgeInsets.only(bottom: 14),
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: _red.withOpacity(.14),
                borderRadius: BorderRadius.circular(12),
                border: Border.all(color: _red.withOpacity(.45)),
              ),
              child: Text(
                'Human review required${_confidence == null ? '' : ' · ${(100 * _confidence!).round()}% confidence'}${_analysisSource == 'csv_fallback' ? ' · Offline fallback used' : ''}',
                style: GoogleFonts.dmSans(color: Colors.white, fontSize: 10, fontWeight: FontWeight.w700),
              ),
            ),

          Container(
            width: double.infinity,
            padding: const EdgeInsets.all(13),
            decoration: BoxDecoration(
              color: _teal.withOpacity(0.13),
              borderRadius: BorderRadius.circular(14),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    Icon(
                      Icons.tips_and_updates_outlined,
                      color: _mint,
                      size: 17,
                    ),
                    const SizedBox(width: 7),
                    Text(
                      'Suggested Action',
                      style: GoogleFonts.dmSans(
                        color: _mint,
                        fontWeight: FontWeight.w800,
                        fontSize: 10,
                      ),
                    ),
                  ],
                ),

                const SizedBox(height: 7),

                Text(
                  _suggestion,
                  style: GoogleFonts.dmSans(
                    color: Colors.white.withOpacity(0.78),
                    fontSize: 10,
                    height: 1.5,
                  ),
                ),
              ],
            ),
          ),

          const SizedBox(height: 14),

          _PrimaryButton(
            text: 'Add to Complaints List',
            icon: Icons.add_circle_outline_rounded,
            onPressed: _addToComplaints,
          ),

          const SizedBox(height: 9),

          SizedBox(
            width: double.infinity,
            height: 44,
            child: OutlinedButton.icon(
              onPressed: _openComplaintsList,
              icon: Icon(Icons.list_alt_rounded, color: _mint, size: 17),
              label: Text(
                'View Complaints List',
                style: GoogleFonts.dmSans(
                  color: _mint,
                  fontSize: 10,
                  fontWeight: FontWeight.w700,
                ),
              ),
              style: OutlinedButton.styleFrom(
                side: BorderSide(color: _mint.withOpacity(0.35)),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(14),
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _resultChip(String label, String value) {
    return Container(
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: Colors.white.withOpacity(0.07),
        borderRadius: BorderRadius.circular(12),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            label,
            style: GoogleFonts.dmSans(
              color: Colors.white.withOpacity(0.45),
              fontSize: 8,
            ),
          ),
          const SizedBox(height: 3),
          Text(
            value,
            style: GoogleFonts.dmSans(
              color: _mint,
              fontSize: 10,
              fontWeight: FontWeight.w800,
            ),
          ),
        ],
      ),
    );
  }
}

// =============================================================================
// 2. ATTENDANCE
// =============================================================================

class WardenAttendanceScreen extends StatefulWidget {
  final String hostelName;

  const WardenAttendanceScreen({super.key, required this.hostelName});

  @override
  State<WardenAttendanceScreen> createState() => _WardenAttendanceScreenState();
}

class _WardenAttendanceScreenState extends State<WardenAttendanceScreen> {
  List<Map<String, dynamic>> _students = [];
  final TextEditingController _studentSearchController =
      TextEditingController();
  DateTime _selectedDate = DateTime.now();
  String _selectedFloor = 'All';
  String _selectedRoom = 'All';
  bool _loading = true;
  List<Map<String, dynamic>> _events = [];
  List<Map<String, dynamic>> _hostelLocations = [];
  // Round 21: live inside/outside counts, failed-scan count and the extra
  // time and IN/OUT filters.
  Map<String, dynamic> _summary = {};
  int? _hostelId;
  int _suspiciousCount = 0;
  TimeOfDay? _fromTime;
  TimeOfDay? _toTime;
  String _direction = 'All';

  String get _dateKey =>
      '${_selectedDate.year.toString().padLeft(4, '0')}-${_selectedDate.month.toString().padLeft(2, '0')}-${_selectedDate.day.toString().padLeft(2, '0')}';

  @override
  void initState() {
    super.initState();
    _loadAttendance();
  }

  @override
  void dispose() {
    _studentSearchController.dispose();
    super.dispose();
  }

  List<String> get _floorOptions {
    final floors =
        (_hostelLocations.isNotEmpty ? _hostelLocations : _students)
            .map((student) => student['floor']?.toString().trim() ?? '')
            .map((floor) => floor.isEmpty ? '' : floor)
            .where((floor) => floor.isNotEmpty && floor != 'null')
            .toSet()
            .toList()
          ..sort();
    return ['All', ...floors];
  }

  List<String> get _roomOptions {
    final rooms =
        (_hostelLocations.isNotEmpty ? _hostelLocations : _students)
            .where(
              (student) =>
                  _selectedFloor == 'All' ||
                  (student['floor'] ?? student['floor_label'])?.toString() ==
                      _selectedFloor,
            )
            .map(
              (student) =>
                  (student['room'] ?? student['room_number'])?.toString().trim() ?? '',
            )
            .where((room) => room.isNotEmpty && room != 'null')
            .toSet()
            .toList()
          ..sort();
    return ['All', ...rooms];
  }

  List<Map<String, dynamic>> get _visibleStudents {
    final search = _studentSearchController.text.trim().toLowerCase();
    return _students.where((student) {
      final name = student['name']?.toString().toLowerCase() ?? '';
      final matchesName = search.isEmpty || name.contains(search);
      final matchesFloor =
          _selectedFloor == 'All' ||
          student['floor']?.toString() == _selectedFloor;
      final matchesRoom =
          _selectedRoom == 'All' ||
          student['room']?.toString() == _selectedRoom;
      return matchesName && matchesFloor && matchesRoom;
    }).toList();
  }

  List<Map<String, dynamic>> get _visibleEvents {
    final search = _studentSearchController.text.trim().toLowerCase();
    return _events.where((event) {
      final name = event['student_name']?.toString().toLowerCase() ?? '';
      final floor = event['floor_label']?.toString() ?? '';
      final room = event['room_number']?.toString() ?? '';
      final direction = event['direction']?.toString().toLowerCase() ?? '';
      final time = _eventTime(event);
      final minute = time == null ? null : time.hour * 60 + time.minute;
      final from = _fromTime == null ? null : _fromTime!.hour * 60 + _fromTime!.minute;
      final to = _toTime == null ? null : _toTime!.hour * 60 + _toTime!.minute;
      return (search.isEmpty || name.contains(search)) &&
          (_selectedFloor == 'All' || floor == _selectedFloor) &&
          (_selectedRoom == 'All' || room == _selectedRoom) &&
          (_direction == 'All' || direction == _direction.toLowerCase()) &&
          (from == null || (minute != null && minute >= from)) &&
          (to == null || (minute != null && minute <= to));
    }).toList();
  }

  String _clockLabel(TimeOfDay? time, String fallback) {
    if (time == null) return fallback;
    final hour = time.hour % 12 == 0 ? 12 : time.hour % 12;
    return '$hour:${time.minute.toString().padLeft(2, '0')} ${time.hour >= 12 ? 'PM' : 'AM'}';
  }

  Future<void> _chooseTime({required bool from}) async {
    final picked = await showTimePicker(
      context: context,
      initialTime: (from ? _fromTime : _toTime) ??
          (from ? const TimeOfDay(hour: 0, minute: 0) : const TimeOfDay(hour: 23, minute: 59)),
      builder: (context, child) => Theme(
        data: Theme.of(context).copyWith(
          colorScheme: const ColorScheme.light(
            primary: Color(0xFF0A6B6E),
            onPrimary: Colors.white,
            surface: Color(0xFFF2F5F5),
            onSurface: Colors.black87,
          ),
        ),
        child: child!,
      ),
    );
    if (picked == null || !mounted) return;
    setState(() {
      if (from) {
        _fromTime = picked;
      } else {
        _toTime = picked;
      }
    });
  }

  Future<void> _loadAttendance() async {
    setState(() => _loading = true);
    try {
      final assigned = await Api().getWardenAssignedHostel();
      final hostel = Map<String, dynamic>.from(assigned['hostel'] as Map);
      final hostelId = int.parse(hostel['id'].toString());
      final dashboard = await Api().getQrAttendanceDashboard(
        hostelId,
        date: _dateKey,
      );
      final dailyRows = List<dynamic>.from(
        dashboard['daily_attendance'] as List? ?? const [],
      );
      final dailyByStudent = <String, Map<String, dynamic>>{
        for (final row in dailyRows)
          Map<String, dynamic>.from(row as Map)['student_user_id'].toString():
              Map<String, dynamic>.from(row),
      };
      final residents = List<dynamic>.from(
        dashboard['residents'] as List? ?? const [],
      );
      final locations = List<dynamic>.from(
        dashboard['locations'] as List? ?? const [],
      );
      var suspicious = 0;
      try {
        suspicious = (await Api().getSuspiciousScans(hostelId, date: _dateKey)).length;
      } catch (_) {}
      if (!mounted) return;
      setState(() {
        _hostelId = hostelId;
        _summary = Map<String, dynamic>.from(dashboard['summary'] as Map? ?? const {});
        _suspiciousCount = suspicious;
        _students = residents.whereType<Map>().map((row) {
          final item = Map<String, dynamic>.from(row);
          final daily = dailyByStudent[item['student_id'].toString()];
          return {
            'id': item['student_id'],
            'name': item['name'] ?? 'Resident',
            'room': item['room_number'],
            'floor': item['floor_label'],
            'bed': item['bed_number'],
            'present': daily != null,
            'direction': daily?['direction'],
            'event_count': daily?['event_count'] ?? 0,
          };
        }).toList();
        _events =
            List<dynamic>.from(dashboard['recent_events'] as List? ?? const [])
                .whereType<Map>()
                .map((row) => Map<String, dynamic>.from(row))
                .toList();
        _hostelLocations = locations.whereType<Map>().map((row) {
          final item = Map<String, dynamic>.from(row);
          return {
            'floor': item['floor_label'],
            'room': item['room_number'],
          };
        }).toList();
        _selectedFloor = 'All';
        _selectedRoom = 'All';
        _loading = false;
      });
    } catch (error) {
      if (mounted) {
        setState(() => _loading = false);
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
      }
    }
  }

  Future<void> _chooseDate() async {
    DateTime draft = _selectedDate;
    final date = await showDialog<DateTime>(
      context: context,
      useRootNavigator: false,
      builder: (dialogContext) => StatefulBuilder(
        builder: (dialogContext, setDialogState) => Dialog(
          insetPadding: const EdgeInsets.symmetric(
            horizontal: 24,
            vertical: 24,
          ),
          backgroundColor: const Color(0xFFF2F5F5),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(24),
          ),
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 340),
            child: Padding(
              padding: const EdgeInsets.fromLTRB(12, 18, 12, 10),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 10),
                    child: Align(
                      alignment: Alignment.centerLeft,
                      child: Text(
                        'Select attendance date',
                        style: GoogleFonts.dmSans(
                          fontWeight: FontWeight.w800,
                          fontSize: 16,
                          color: const Color(0xFF06383A),
                        ),
                      ),
                    ),
                  ),
                  // Round 18: dark text on the light dialog so every date is readable.
                  Theme(
                    data: Theme.of(context).copyWith(
                      colorScheme: const ColorScheme.light(
                        primary: Color(0xFF0A6B6E),
                        onPrimary: Colors.white,
                        surface: Color(0xFFF2F5F5),
                        onSurface: Colors.black87,
                      ),
                      textTheme: Theme.of(context).textTheme.apply(bodyColor: Colors.black87, displayColor: Colors.black87),
                      // The app's dark date-picker theme uses white text; override it here.
                      datePickerTheme: DatePickerThemeData(
                        weekdayStyle: const TextStyle(color: Colors.black54, fontWeight: FontWeight.w600),
                        subHeaderForegroundColor: Colors.black87,
                        dayForegroundColor: WidgetStateProperty.resolveWith((st) => st.contains(WidgetState.selected) ? Colors.white : (st.contains(WidgetState.disabled) ? Colors.black26 : Colors.black87)),
                        dayBackgroundColor: WidgetStateProperty.resolveWith((st) => st.contains(WidgetState.selected) ? const Color(0xFF0A6B6E) : Colors.transparent),
                        todayForegroundColor: WidgetStateProperty.resolveWith((st) => st.contains(WidgetState.selected) ? Colors.white : const Color(0xFF0A6B6E)),
                        todayBackgroundColor: WidgetStateProperty.resolveWith((st) => st.contains(WidgetState.selected) ? const Color(0xFF0A6B6E) : Colors.transparent),
                        todayBorder: const BorderSide(color: Color(0xFF0A6B6E)),
                        yearForegroundColor: WidgetStateProperty.resolveWith((st) => st.contains(WidgetState.selected) ? Colors.white : Colors.black87),
                        yearBackgroundColor: WidgetStateProperty.resolveWith((st) => st.contains(WidgetState.selected) ? const Color(0xFF0A6B6E) : Colors.transparent),
                      ),
                    ),
                    child: CalendarDatePicker(
                      initialDate: draft,
                      firstDate: DateTime(2024),
                      lastDate: DateTime(2100),
                      onDateChanged: (value) =>
                          setDialogState(() => draft = value),
                    ),
                  ),
                  Row(
                    mainAxisAlignment: MainAxisAlignment.end,
                    children: [
                      TextButton(
                        onPressed: () => Navigator.pop(dialogContext),
                        child: const Text('Cancel'),
                      ),
                      TextButton(
                        onPressed: () => Navigator.pop(dialogContext, draft),
                        child: const Text('Done'),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
    if (date == null || !mounted) return;
    setState(() => _selectedDate = date);
    await _loadAttendance();
  }

  Future<void> _downloadPdf() async {
    final rows = _visibleEvents;
    final filters = [
      'Date: $_dateKey',
      '${_clockLabel(_fromTime, '12:00 AM')} to ${_clockLabel(_toTime, '11:59 PM')}',
      'Floor: ${_selectedFloor == 'All' ? 'All' : _floorDisplayLabel(_selectedFloor)}',
      'Room: $_selectedRoom',
      if (_direction != 'All') '$_direction only',
      if (_studentSearchController.text.trim().isNotEmpty) 'Name: ${_studentSearchController.text.trim()}',
      '${rows.length} ${rows.length == 1 ? 'entry' : 'entries'}',
    ].join('  |  ');
    final report = pw.Document();
    report.addPage(
      pw.MultiPage(
        build: (_) => [
          pw.Text(
            'StayBuddy Attendance Report',
            style: pw.TextStyle(fontSize: 20, fontWeight: pw.FontWeight.bold),
          ),
          pw.SizedBox(height: 6),
          pw.Text(widget.hostelName),
          pw.SizedBox(height: 4),
          pw.Text(filters, style: const pw.TextStyle(fontSize: 10)),
          pw.SizedBox(height: 18),
          if (rows.isEmpty)
            pw.Text('No Attendance Record')
          else
            pw.Table.fromTextArray(
              headers: const [
                '#',
                'Resident',
                'Floor',
                'Room',
                'Bed',
                'IN/OUT',
                'Date',
                'Time',
              ],
              data: rows
                  .asMap()
                  .entries
                  .map(
                    (entry) => [
                      '${entry.key + 1}',
                      entry.value['student_name']?.toString() ?? 'Resident',
                      entry.value['floor_label']?.toString() ?? '-',
                      entry.value['room_number']?.toString() ?? '-',
                      entry.value['bed_number']?.toString() ?? '-',
                      entry.value['direction']?.toString().toUpperCase() ?? '-',
                      _eventDay(entry.value),
                      _eventClock(entry.value),
                    ],
                  )
                  .toList(),
            ),
        ],
      ),
    );
    await Printing.sharePdf(
      bytes: await report.save(),
      filename: 'attendance-$_dateKey.pdf',
    );
  }

  String _eventDay(Map<String, dynamic> event) {
    final time = _eventTime(event);
    if (time == null) return '-';
    const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    return '${time.day.toString().padLeft(2, '0')} ${months[time.month - 1]} ${time.year}';
  }

  String _eventClock(Map<String, dynamic> event) {
    final time = DateTime.tryParse(event['occurred_at']?.toString() ?? '')?.toLocal();
    if (time == null) return '—';
    final hour = time.hour % 12 == 0 ? 12 : time.hour % 12;
    return '$hour:${time.minute.toString().padLeft(2, '0')} ${time.hour >= 12 ? 'PM' : 'AM'}';
  }

  Widget _filterDropdown({
    required String value,
    required String hint,
    required IconData icon,
    required List<String> options,
    required ValueChanged<String?> onChanged,
  }) {
    return DropdownButtonFormField<String>(
      value: value,
      isExpanded: true,
      dropdownColor: const Color(0xFF07393C),
      iconEnabledColor: Colors.white70,
      style: GoogleFonts.dmSans(color: Colors.white, fontSize: 9),
      decoration: _inputDecoration(hint, icon: icon),
      items: options
          .map(
            (option) => DropdownMenuItem(
              value: option,
              child: Text(
                option == 'All'
                    ? 'All'
                    : hint == 'Room'
                    ? 'Room $option'
                    : _floorDisplayLabel(option),
                style: GoogleFonts.dmSans(color: Colors.white, fontSize: 9),
              ),
            ),
          )
          .toList(),
      onChanged: onChanged,
    );
  }

  String _floorDisplayLabel(String floor) {
    final normalized = floor.trim();
    if (normalized.toLowerCase().startsWith('floor ') ||
        normalized.toLowerCase().contains('ground') ||
        normalized.toLowerCase().contains('basement')) {
      return normalized;
    }
    return 'Floor $normalized';
  }

  Widget _studentFilters() {
    return _GlassCard(
      padding: const EdgeInsets.all(12),
      child: Column(
        children: [
          TextField(
            controller: _studentSearchController,
            onChanged: (_) => setState(() {}),
            style: GoogleFonts.dmSans(color: Colors.white, fontSize: 10),
            decoration:
                _inputDecoration(
                  'Search by resident name',
                  icon: Icons.search_rounded,
                ).copyWith(
                  suffixIcon: _studentSearchController.text.isEmpty
                      ? null
                      : IconButton(
                          onPressed: () {
                            _studentSearchController.clear();
                            setState(() {});
                          },
                          icon: const Icon(Icons.close_rounded, size: 17),
                          color: Colors.white70,
                        ),
                ),
          ),
          const SizedBox(height: 10),
          Row(
            children: [
              Expanded(
                child: _filterDropdown(
                  value: _selectedFloor,
                  hint: 'Floor',
                  icon: Icons.layers_outlined,
                  options: _floorOptions,
                  onChanged: (floor) => setState(() {
                    _selectedFloor = floor ?? 'All';
                    _selectedRoom = 'All';
                  }),
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: _filterDropdown(
                  value: _selectedRoom,
                  hint: 'Room',
                  icon: Icons.meeting_room_outlined,
                  options: _roomOptions,
                  onChanged: (room) =>
                      setState(() => _selectedRoom = room ?? 'All'),
                ),
              ),
            ],
          ),
          const SizedBox(height: 10),
          Row(
            children: [
              Expanded(child: _timeField(from: true)),
              const SizedBox(width: 10),
              Expanded(child: _timeField(from: false)),
            ],
          ),
          const SizedBox(height: 10),
          Row(
            children: [
              for (final option in const ['All', 'IN', 'OUT']) ...[
                Expanded(
                  child: InkWell(
                    borderRadius: BorderRadius.circular(20),
                    onTap: () => setState(() => _direction = option),
                    child: Container(
                      padding: const EdgeInsets.symmetric(vertical: 8),
                      decoration: BoxDecoration(
                        color: _direction == option ? _teal : Colors.white.withOpacity(0.06),
                        borderRadius: BorderRadius.circular(20),
                        border: Border.all(color: _direction == option ? _teal : _mint.withOpacity(0.45)),
                      ),
                      child: Text(
                        option == 'All' ? 'All' : '$option only',
                        textAlign: TextAlign.center,
                        style: GoogleFonts.dmSans(color: Colors.white, fontSize: 10, fontWeight: FontWeight.w700),
                      ),
                    ),
                  ),
                ),
                if (option != 'OUT') const SizedBox(width: 8),
              ],
            ],
          ),
        ],
      ),
    );
  }

  Widget _timeField({required bool from}) {
    final value = from ? _fromTime : _toTime;
    return InkWell(
      borderRadius: BorderRadius.circular(12),
      onTap: () => _chooseTime(from: from),
      child: InputDecorator(
        decoration: _inputDecoration(from ? 'From' : 'To', icon: Icons.schedule_rounded).copyWith(
          suffixIcon: value == null
              ? null
              : IconButton(
                  tooltip: 'Clear time',
                  onPressed: () => setState(() => from ? _fromTime = null : _toTime = null),
                  icon: const Icon(Icons.close_rounded, size: 16),
                  color: Colors.white70,
                ),
        ),
        child: Text(
          '${from ? 'From' : 'To'} ${_clockLabel(value, from ? '12:00 AM' : '11:59 PM')}',
          style: GoogleFonts.dmSans(color: Colors.white, fontSize: 10),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    // Attendance is one student per selected day, not one percentage point per
    // IN/OUT movement.  Build the set from the actual QR event list so an IN
    // followed by an OUT still counts as one recorded resident.
    final residentIds = _students
        .map((student) => student['id']?.toString())
        .whereType<String>()
        .toSet();
    final recordedIds = _events
        .map((event) => (event['student_user_id'] ?? event['student_id'] ?? event['user_id'])?.toString())
        .whereType<String>()
        .where(residentIds.contains)
        .toSet();
    final recordedNames = _events
        .map((event) => event['student_name']?.toString().trim().toLowerCase())
        .whereType<String>()
        .where((name) => name.isNotEmpty)
        .toSet();
    final present = _students.where((student) {
      final id = student['id']?.toString();
      final name = student['name']?.toString().trim().toLowerCase() ?? '';
      return recordedIds.contains(id) || recordedNames.contains(name);
    }).length;

    final percentage = _students.isEmpty
        ? 0
        : ((present / _students.length) * 100).round();

    return _WardenPage(
      title: 'Attendance',
      hostelName: widget.hostelName,
      child: SingleChildScrollView(
        physics: const BouncingScrollPhysics(),
        padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
        child: Column(
          children: [
            _GlassCard(
              child: InkWell(
                onTap: _chooseDate,
                child: Row(
                  children: [
                    Icon(Icons.calendar_month_rounded, color: _mint),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            'Attendance day & date',
                            style: GoogleFonts.dmSans(
                              color: Colors.white70,
                              fontSize: 9,
                            ),
                          ),
                          Text(
                            '${_selectedDate.day}/${_selectedDate.month}/${_selectedDate.year}',
                            style: GoogleFonts.dmSans(
                              color: Colors.white,
                              fontWeight: FontWeight.w800,
                            ),
                          ),
                        ],
                      ),
                    ),
                    Icon(Icons.edit_calendar_outlined, color: _mint),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 12),
            _GlassCard(
              child: Row(
                children: [
                  _attendanceStat('${_students.length}', 'Residents'),
                  _attendanceStat('${_summary['inside'] ?? 0}', 'Inside now'),
                  _attendanceStat('${_summary['outside'] ?? 0}', 'Outside now'),
                  _attendanceStat('$percentage%', 'Attendance'),
                ],
              ),
            ),
            const SizedBox(height: 12),
            InkWell(
              borderRadius: BorderRadius.circular(18),
              onTap: _hostelId == null
                  ? null
                  : () async {
                      await Navigator.push(
                        context,
                        MaterialPageRoute(
                          builder: (_) => WardenSuspiciousScansScreen(
                            hostelName: widget.hostelName,
                            hostelId: _hostelId!,
                            date: _selectedDate,
                          ),
                        ),
                      );
                      if (mounted) _loadAttendance();
                    },
              child: _GlassCard(
                padding: const EdgeInsets.all(12),
                borderColor: _suspiciousCount > 0 ? const Color(0x99F5C451) : null,
                child: Row(
                  children: [
                    Icon(Icons.warning_amber_rounded, color: _suspiciousCount > 0 ? const Color(0xFFF5C451) : _mint, size: 21),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Text(
                        'Suspicious scans',
                        style: GoogleFonts.dmSans(color: Colors.white, fontSize: 12, fontWeight: FontWeight.w700),
                      ),
                    ),
                    Container(
                      padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 2),
                      decoration: BoxDecoration(
                        color: _suspiciousCount > 0 ? const Color(0xFFF5C451) : Colors.white.withOpacity(0.12),
                        borderRadius: BorderRadius.circular(10),
                      ),
                      child: Text(
                        '$_suspiciousCount',
                        style: GoogleFonts.dmSans(
                          color: _suspiciousCount > 0 ? const Color(0xFF3B2A00) : Colors.white,
                          fontSize: 11,
                          fontWeight: FontWeight.w800,
                        ),
                      ),
                    ),
                    const SizedBox(width: 6),
                    const Icon(Icons.chevron_right_rounded, color: Colors.white70),
                  ],
                ),
              ),
            ),

            const SizedBox(height: 12),
            _GlassCard(
              padding: const EdgeInsets.all(12),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Icon(Icons.qr_code_2_rounded, color: _mint, size: 21),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      'This is a read-only QR attendance register. Every scanned IN/OUT entry is saved with the resident, date, time, floor, room and bed.',
                      style: GoogleFonts.dmSans(
                        color: Colors.white70,
                        fontSize: 10,
                        height: 1.35,
                      ),
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 12),
            _studentFilters(),
            const SizedBox(height: 14),

            if (_loading)
              const Padding(
                padding: EdgeInsets.all(32),
                child: CircularProgressIndicator(),
              )
            else if (_visibleEvents.isEmpty)
              Padding(
                padding: const EdgeInsets.symmetric(vertical: 28),
                child: Text(
                  'No Attendance Record',
                  style: GoogleFonts.dmSans(
                    color: Colors.white70,
                    fontSize: 10,
                  ),
                ),
              )
            else
              ..._visibleEvents.map(_attendanceEventCard),

            const SizedBox(height: 8),

            SizedBox(
              width: double.infinity,
              child: OutlinedButton.icon(
                onPressed: _downloadPdf,
                icon: const Icon(Icons.picture_as_pdf_outlined),
                label: const Text('Download attendance PDF'),
                style: OutlinedButton.styleFrom(
                  foregroundColor: _mint,
                  side: BorderSide(color: _mint.withOpacity(0.5)),
                  padding: const EdgeInsets.symmetric(vertical: 14),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  DateTime? _eventTime(Map<String, dynamic> event) =>
      DateTime.tryParse(event['occurred_at']?.toString() ?? '')?.toLocal();

  String _eventDateTime(Map<String, dynamic> event) {
    final time = _eventTime(event);
    if (time == null) return 'Date and time unavailable';
    const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    final hour = time.hour % 12 == 0 ? 12 : time.hour % 12;
    return '${time.day.toString().padLeft(2, '0')} ${months[time.month - 1]} ${time.year}  •  $hour:${time.minute.toString().padLeft(2, '0')} ${time.hour >= 12 ? 'PM' : 'AM'}';
  }

  Widget _attendanceEventCard(Map<String, dynamic> event) {
    final isIn = event['direction']?.toString().toLowerCase() == 'in';
    final name = event['student_name']?.toString() ?? 'Resident';
    return Padding(
      padding: const EdgeInsets.only(bottom: 9),
      child: _GlassCard(
        padding: const EdgeInsets.all(13),
        borderColor: isIn ? const Color(0x9950D6B6) : const Color(0x995AA8B7),
        child: Row(
          children: [
            Container(
              width: 43, height: 43,
              decoration: BoxDecoration(color: isIn ? _teal : const Color(0xFF256C6E), borderRadius: BorderRadius.circular(13)),
              child: Icon(isIn ? Icons.login_rounded : Icons.logout_rounded, color: Colors.white),
            ),
            const SizedBox(width: 11),
            Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Row(children: [Expanded(child: Text(name, maxLines: 1, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 13))), Text(isIn ? 'IN' : 'OUT', style: GoogleFonts.dmSans(color: isIn ? _mint : const Color(0xFF9BD9E4), fontSize: 10, fontWeight: FontWeight.w800))]),
              const SizedBox(height: 3), Text(_eventDateTime(event), style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 10)),
              const SizedBox(height: 6), Text('Floor ${event['floor_label'] ?? '—'}  •  Room ${event['room_number'] ?? '—'}  •  Bed ${event['bed_number'] ?? '—'}', style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 10, fontWeight: FontWeight.w700)),
              if (event['source']?.toString() == 'qr') ...[
                const SizedBox(height: 4),
                Row(children: [
                  const Icon(Icons.verified_user_outlined, size: 12, color: Color(0xFF9FE1CB)),
                  const SizedBox(width: 4),
                  Expanded(child: Text('Location and registration checked', style: GoogleFonts.dmSans(color: const Color(0xFF9FE1CB), fontSize: 10))),
                ]),
              ],
            ])),
          ],
        ),
      ),
    );
  }

  Widget _attendanceStat(String value, String label) {
    return Expanded(
      child: Column(
        children: [
          Text(
            value,
            style: GoogleFonts.dmSans(
              color: _mint,
              fontWeight: FontWeight.w800,
              fontSize: 16,
            ),
          ),
          Text(
            label,
            textAlign: TextAlign.center,
            style: GoogleFonts.dmSans(
              color: Colors.white.withOpacity(0.5),
              fontSize: 8,
            ),
          ),
        ],
      ),
    );
  }
}

// Round 21: gate scans that were refused (outside the hostel, another hostel's
// QR, not a registered resident).
class WardenSuspiciousScansScreen extends StatefulWidget {
  final String hostelName;
  final int hostelId;
  final DateTime date;

  const WardenSuspiciousScansScreen({
    super.key,
    required this.hostelName,
    required this.hostelId,
    required this.date,
  });

  @override
  State<WardenSuspiciousScansScreen> createState() => _WardenSuspiciousScansScreenState();
}

class _WardenSuspiciousScansScreenState extends State<WardenSuspiciousScansScreen> {
  List<Map<String, dynamic>> _scans = [];
  bool _loading = true;

  String get _dateKey =>
      '${widget.date.year.toString().padLeft(4, '0')}-${widget.date.month.toString().padLeft(2, '0')}-${widget.date.day.toString().padLeft(2, '0')}';

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final rows = await Api().getSuspiciousScans(widget.hostelId, date: _dateKey);
      if (!mounted) return;
      setState(() {
        _scans = rows.whereType<Map>().map((row) => Map<String, dynamic>.from(row)).toList();
        _loading = false;
      });
    } catch (error) {
      if (!mounted) return;
      setState(() => _loading = false);
      _mobileToast(context, error.toString().replaceFirst('Exception: ', ''), error: true);
    }
  }

  String _reason(Map<String, dynamic> scan) {
    switch (scan['reason']?.toString()) {
      case 'outside_boundary':
        return 'Outside hostel boundary';
      case 'wrong_hostel':
        return 'QR of another hostel';
      case 'not_registered':
        return 'Not a registered resident';
      case 'no_location':
        return 'Location turned off';
      default:
        return 'Invalid QR code';
    }
  }

  String _details(Map<String, dynamic> scan) {
    final time = DateTime.tryParse(scan['created_at']?.toString() ?? '')?.toLocal();
    const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    final parts = <String>[];
    if (time != null) {
      final hour = time.hour % 12 == 0 ? 12 : time.hour % 12;
      parts.add('${time.day.toString().padLeft(2, '0')} ${months[time.month - 1]} ${time.year}');
      parts.add('$hour:${time.minute.toString().padLeft(2, '0')} ${time.hour >= 12 ? 'PM' : 'AM'}');
    }
    final direction = scan['direction']?.toString();
    if (direction == 'in' || direction == 'out') parts.add(direction!.toUpperCase());
    final distance = scan['distance_m'];
    if (distance is num) {
      parts.add(distance >= 1000 ? '${(distance / 1000).toStringAsFixed(1)} km away' : '${distance.round()} m away');
    }
    final reason = scan['reason']?.toString();
    if (reason == 'wrong_hostel' && scan['student_hostel'] != null) {
      parts.add('resident of ${scan['student_hostel']}');
      if (scan['gate_hostel'] != null) parts.add('scanned ${scan['gate_hostel']} QR');
    } else if (scan['room_number'] != null) {
      parts.add('${scan['floor_label'] ?? 'Ground Floor'}  •  Room ${scan['room_number']}');
    }
    return parts.join('  •  ');
  }

  @override
  Widget build(BuildContext context) {
    return _WardenPage(
      title: 'Suspicious scans',
      hostelName: widget.hostelName,
      child: RefreshIndicator(
        onRefresh: _load,
        child: ListView(
          physics: const AlwaysScrollableScrollPhysics(parent: BouncingScrollPhysics()),
          padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
          children: [
            _GlassCard(
              padding: const EdgeInsets.all(12),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Icon(Icons.shield_outlined, color: _mint, size: 21),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      'Gate scans refused on ${widget.date.day}/${widget.date.month}/${widget.date.year}. A scan is only accepted when the resident is registered at this hostel and is inside the hostel boundary.',
                      style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 10, height: 1.35),
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 12),
            if (_loading)
              const Padding(padding: EdgeInsets.all(32), child: Center(child: CircularProgressIndicator()))
            else if (_scans.isEmpty)
              Padding(
                padding: const EdgeInsets.symmetric(vertical: 28),
                child: Center(
                  child: Text('No suspicious scans', style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 10)),
                ),
              )
            else
              ..._scans.map(
                (scan) => Padding(
                  padding: const EdgeInsets.only(bottom: 9),
                  child: _GlassCard(
                    padding: const EdgeInsets.all(13),
                    borderColor: const Color(0x99F5C451),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          children: [
                            Expanded(
                              child: Text(
                                scan['student_name']?.toString() ?? 'Resident',
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 13),
                              ),
                            ),
                            Container(
                              padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                              decoration: BoxDecoration(color: const Color(0xFFF5C451), borderRadius: BorderRadius.circular(6)),
                              child: Text(
                                _reason(scan),
                                style: GoogleFonts.dmSans(color: const Color(0xFF3B2A00), fontSize: 10, fontWeight: FontWeight.w800),
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 4),
                        Text(_details(scan), style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 10)),
                      ],
                    ),
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }
}

// =============================================================================
// 3. ANNOUNCEMENTS
// =============================================================================

class WardenAnnouncementsScreen extends StatefulWidget {
  final String hostelName;

  const WardenAnnouncementsScreen({super.key, required this.hostelName});

  @override
  State<WardenAnnouncementsScreen> createState() =>
      _WardenAnnouncementsScreenState();
}

class _WardenAnnouncementsScreenState extends State<WardenAnnouncementsScreen> {
  final _titleCtrl = TextEditingController();

  final _bodyCtrl = TextEditingController();

  List<Map<String, dynamic>> _items = [];
  bool _loading = true;
  DateTime _day = DateUtils.dateOnly(DateTime.now());

  String _annTime(dynamic raw) {
    final d = DateTime.tryParse('$raw')?.toLocal();
    if (d == null) return '';
    final h = d.hour % 12 == 0 ? 12 : d.hour % 12;
    return '$h:${d.minute.toString().padLeft(2, '0')} ${d.hour < 12 ? 'AM' : 'PM'}';
  }

  List<Map<String, dynamic>> get _dayItems => _items.where((item) {
        final d = DateTime.tryParse('${item['created_at']}')?.toLocal();
        return d != null && DateUtils.isSameDay(d, _day);
      }).toList();

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final rows = await Api().getWardenAnnouncements();
      if (!mounted) return;
      setState(() {
        _items = rows
            .whereType<Map>()
            .map((row) => Map<String, dynamic>.from(row))
            .toList();
        _loading = false;
      });
    } catch (error) {
      if (mounted) {
        setState(() => _loading = false);
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
      }
    }
  }

  @override
  void dispose() {
    _titleCtrl.dispose();
    _bodyCtrl.dispose();
    super.dispose();
  }

  Future<void> _post() async {
    final title = _titleCtrl.text.trim();

    final body = _bodyCtrl.text.trim();

    if (title.isEmpty || body.isEmpty) {
      _mobileToast(context, 'Enter title and announcement.', error: true);
      return;
    }

    try {
      final assigned = await Api().getWardenAssignedHostel();
      final hostel = Map<String, dynamic>.from(assigned['hostel'] as Map);
      await Api().postAnnouncement(
        hostelId: int.parse(hostel['id'].toString()),
        title: title,
        body: body,
      );
      if (!mounted) return;
      _titleCtrl.clear();
      _bodyCtrl.clear();
      FocusScope.of(context).unfocus();
      _mobileToast(context, 'Announcement posted successfully.');
      await _load();
    } catch (error) {
      if (mounted)
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
    }
  }

  @override
  Widget build(BuildContext context) {
    return _WardenPage(
      title: 'Announcements',
      hostelName: widget.hostelName,
      child: SingleChildScrollView(
        physics: const BouncingScrollPhysics(),
        padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
        child: Column(
          children: [
            _GlassCard(
              child: Column(
                children: [
                  TextField(
                    controller: _titleCtrl,
                    style: const TextStyle(color: Colors.white),
                    decoration: _inputDecoration(
                      'Announcement title',
                      icon: Icons.title_rounded,
                    ),
                  ),

                  const SizedBox(height: 10),

                  TextField(
                    controller: _bodyCtrl,
                    maxLines: 4,
                    style: const TextStyle(color: Colors.white),
                    decoration: _inputDecoration(
                      'Write announcement...',
                      icon: Icons.notes_rounded,
                    ),
                  ),

                  const SizedBox(height: 12),

                  _PrimaryButton(
                    text: 'Post Announcement',
                    icon: Icons.campaign_rounded,
                    onPressed: _post,
                  ),
                ],
              ),
            ),

            const SizedBox(height: 14),

            if (_loading)
              const Padding(
                padding: EdgeInsets.all(28),
                child: CircularProgressIndicator(),
              )
            else ...[
              DayPickerBar(
                date: _day,
                caption: 'Daily announcements · Tap to choose a date',
                helpText: 'Choose an announcement date',
                onChanged: (d) => setState(() => _day = d),
              ),
              const SizedBox(height: 12),
              if (_dayItems.isEmpty)
                _emptyMessage(DateUtils.isSameDay(_day, DateTime.now()) ? 'No announcements posted today.' : 'No announcements were posted on this day.')
              else
              ..._dayItems.map(
                (item) => Padding(
                  padding: const EdgeInsets.only(bottom: 9),
                  child: _GlassCard(
                    child: Row(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Container(
                          width: 42,
                          height: 42,
                          decoration: BoxDecoration(
                            color: _teal.withOpacity(0.15),
                            borderRadius: BorderRadius.circular(13),
                          ),
                          child: Icon(Icons.campaign_outlined, color: _mint),
                        ),

                        const SizedBox(width: 11),

                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                item['title'] ?? '',
                                style: GoogleFonts.dmSans(
                                  color: Colors.white,
                                  fontWeight: FontWeight.w800,
                                  fontSize: 11,
                                ),
                              ),

                              const SizedBox(height: 3),

                              Text(
                                item['body'] ?? '',
                                style: GoogleFonts.dmSans(
                                  color: Colors.white.withOpacity(0.6),
                                  fontSize: 9,
                                  height: 1.4,
                                ),
                              ),

                              const SizedBox(height: 5),

                              Text(
                                _annTime(item['created_at']),
                                style: GoogleFonts.dmSans(
                                  color: _mint,
                                  fontSize: 8,
                                ),
                              ),
                            ],
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

// =============================================================================
// 4. PENALTIES
// =============================================================================

class WardenPenaltiesScreen extends StatefulWidget {
  final String hostelName;

  const WardenPenaltiesScreen({super.key, required this.hostelName});

  @override
  State<WardenPenaltiesScreen> createState() => _WardenPenaltiesScreenState();
}

class _WardenPenaltiesScreenState extends State<WardenPenaltiesScreen> {
  List<Map<String, dynamic>> _penalties = [];
  bool _loading = true;
  DateTime _day = DateUtils.dateOnly(DateTime.now());

  /// Penalties assigned on the chosen day (by penalty date).
  List<Map<String, dynamic>> get _dayPenalties {
    final key = '${_day.year}-${_day.month.toString().padLeft(2, '0')}-${_day.day.toString().padLeft(2, '0')}';
    return _penalties.where((item) {
      final raw = (item['penalty_date'] ?? '').toString();
      if (raw.isNotEmpty) return raw.split('T').first == key;
      final d = DateTime.tryParse('${item['created_at']}')?.toLocal();
      return d != null && DateUtils.isSameDay(d, _day);
    }).toList();
  }

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final rows = await Api().getWardenPenalties();
      if (!mounted) return;
      setState(() {
        _penalties = rows
            .whereType<Map>()
            .map((row) => Map<String, dynamic>.from(row))
            .toList();
        _loading = false;
      });
    } catch (error) {
      if (mounted) {
        setState(() => _loading = false);
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
      }
    }
  }

  Future<void> _viewPenaltyReceipt(Map<String, dynamic> item) async {
    final id = int.tryParse('${item['id'] ?? ''}');
    if (id == null) return;
    try {
      final response = await Api().downloadWardenPenaltyReceipt(id);
      if (!mounted) return;
      final type = response.headers['content-type'] ?? item['receipt_content_type']?.toString() ?? '';
      await showDialog<void>(
        context: context,
        builder: (_) => Dialog(
          child: type.startsWith('image/')
              ? InteractiveViewer(child: Image.memory(response.bodyBytes))
              : SizedBox(width: 700, height: 700, child: PdfPreview(build: (_) async => response.bodyBytes)),
        ),
      );
    } catch (error) {
      if (mounted) _mobileToast(context, error.toString().replaceFirst('Exception: ', ''), error: true);
    }
  }

  Future<void> _confirmPenaltyPayment(Map<String, dynamic> item) async {
    var method = item['payment_method']?.toString() ?? (item['receipt_filename'] != null ? 'Online' : 'Cash');
    var paidAt = DateTime.tryParse('${item['payment_paid_at'] ?? ''}')?.toLocal() ?? DateTime.now();
    final choice = await showDialog<(String, DateTime)>(
      context: context,
      builder: (dialogContext) => StatefulBuilder(builder: (context, setLocal) => AlertDialog(
        title: const Text('Confirm penalty payment'),
        content: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
          const Text('Verify the evidence, then record how and when the payment was actually received.'),
          const SizedBox(height: 14),
          DropdownButtonFormField<String>(value: method, decoration: const InputDecoration(labelText: 'Payment method'), items: const [DropdownMenuItem(value: 'Cash', child: Text('Cash')), DropdownMenuItem(value: 'Online', child: Text('Online transfer'))], onChanged: (value) { if (value != null) setLocal(() => method = value); }),
          const SizedBox(height: 12),
          OutlinedButton.icon(onPressed: () async { final picked = await showDatePicker(context: context, initialDate: paidAt, firstDate: DateTime(2000), lastDate: DateTime.now()); if (picked != null) setLocal(() => paidAt = DateTime(picked.year, picked.month, picked.day, paidAt.hour, paidAt.minute)); }, icon: const Icon(Icons.calendar_month_rounded), label: Text('Paid on ${paidAt.day}/${paidAt.month}/${paidAt.year}')),
        ]),
        actions: [TextButton(onPressed: () => Navigator.pop(dialogContext), child: const Text('Cancel')), FilledButton(onPressed: () => Navigator.pop(dialogContext, (method, paidAt)), child: const Text('Confirm payment'))],
      )),
    );
    if (choice == null) return;
    try {
      await Api().markWardenPenaltyPaid(int.parse('${item['id']}'), paymentMethod: choice.$1, paidAt: choice.$2);
      if (!mounted) return;
      _mobileToast(context, 'Payment confirmed and details recorded.');
      await _load();
    } catch (error) {
      if (mounted) _mobileToast(context, error.toString().replaceFirst('Exception: ', ''), error: true);
    }
  }

  Future<void> _openAddPenalty() async {
    final result = await Navigator.push<Map<String, dynamic>>(
      context,
      MaterialPageRoute(
        builder: (_) => _AddPenaltyScreen(hostelName: widget.hostelName),
      ),
    );

    if (!mounted || result == null) {
      return;
    }

    _mobileToast(context, 'Penalty assigned successfully.');
    await _load();
  }

  @override
  Widget build(BuildContext context) {
    return _WardenPage(
      title: 'Penalties',
      hostelName: widget.hostelName,
      // Round 19: the button sits at the bottom-right of the centred page
      // column instead of the far edge of the window.
      floatingActionButtonLocation: FloatingActionButtonLocation.centerFloat,
      floatingActionButton: SizedBox(
        width: math.min(MediaQuery.sizeOf(context).width - 60, WebCentered.page - 24),
        child: Align(
          alignment: Alignment.centerRight,
          heightFactor: 1,
          child: FloatingActionButton.extended(
            backgroundColor: _teal,
            foregroundColor: Colors.white,
            onPressed: _openAddPenalty,
            icon: const Icon(Icons.add_rounded),
            label: const Text('Add Penalty'),
          ),
        ),
      ),
      child: ListView.separated(
        physics: const BouncingScrollPhysics(),
        padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
        itemCount: _loading
            ? 1
            : 1 + (_dayPenalties.isEmpty ? 1 : _dayPenalties.length),
        separatorBuilder: (_, __) => const SizedBox(height: 9),
        itemBuilder: (_, rawIndex) {
          if (_loading)
            return const Padding(
              padding: EdgeInsets.all(28),
              child: Center(child: CircularProgressIndicator()),
            );
          if (rawIndex == 0)
            return DayPickerBar(
              date: _day,
              caption: 'Penalties assigned · Tap to choose a date',
              helpText: 'Choose a penalty date',
              onChanged: (d) => setState(() => _day = d),
            );
          final index = rawIndex - 1;
          final dayPenalties = _dayPenalties;
          if (dayPenalties.isEmpty)
            return _emptyMessage(DateUtils.isSameDay(_day, DateTime.now()) ? 'No penalties assigned today.' : 'No penalties were assigned on this day.');
          final item = dayPenalties[index];

          final paid = item['status']?.toString() == 'paid';

          return _GlassCard(
            child: Column(
              children: [
                Row(
                  children: [
                    Container(
                      width: 43,
                      height: 43,
                      decoration: BoxDecoration(
                        color: paid
                            ? _green.withOpacity(0.15)
                            : _red.withOpacity(0.15),
                        borderRadius: BorderRadius.circular(13),
                      ),
                      child: Icon(
                        paid ? Icons.check_rounded : Icons.gavel_rounded,
                        color: paid ? _green : _red,
                      ),
                    ),

                    const SizedBox(width: 11),

                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            item['reason'].toString(),
                            style: GoogleFonts.dmSans(
                              color: Colors.white,
                              fontWeight: FontWeight.w800,
                              fontSize: 11,
                            ),
                          ),
                          const SizedBox(height: 2),
                          Text(
                            '${item['student_name']} · ${_allocationDetail(floor: item['floor_label'], room: item['room_number'], bed: item['bed_number'])}',
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: GoogleFonts.dmSans(
                              color: Colors.white.withOpacity(0.5),
                              fontSize: 9,
                            ),
                          ),
                          if (item['penalty_date'] != null) ...[
                            const SizedBox(height: 2),
                            Text(
                              'Penalty date: ${item['penalty_date'].toString().split('T').first}',
                              style: GoogleFonts.dmSans(
                                color: Colors.white.withOpacity(0.42),
                                fontSize: 8,
                              ),
                            ),
                          ],
                        ],
                      ),
                    ),

                    Column(
                      crossAxisAlignment: CrossAxisAlignment.end,
                      children: [
                        Text(
                          formatPkr(item['amount']),
                          style: GoogleFonts.dmSans(
                            color: _mint,
                            fontWeight: FontWeight.w800,
                          ),
                        ),
                        const SizedBox(height: 3),
                        Text(
                          paid ? 'PAID' : item['status'] == 'payment_submitted' ? 'REVIEW' : 'UNPAID',
                          style: GoogleFonts.dmSans(
                            color: paid ? _green : item['status'] == 'payment_submitted' ? _purple : _orange,
                            fontSize: 8,
                            fontWeight: FontWeight.w800,
                          ),
                        ),
                      ],
                    ),
                  ],
                ),

                if (item['receipt_filename'] != null) ...[
                  const SizedBox(height: 9),
                  SizedBox(width: double.infinity, child: OutlinedButton.icon(
                    onPressed: () => _viewPenaltyReceipt(item),
                    icon: const Icon(Icons.receipt_long_rounded, size: 16),
                    label: Text('${paid ? 'View' : 'Review'} receipt · ${item['payment_method'] ?? 'Online'}'),
                    style: OutlinedButton.styleFrom(foregroundColor: _mint, side: BorderSide(color: _mint.withOpacity(.35)), shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(13))),
                  )),
                ],
                if (!paid) ...[
                  const SizedBox(height: 10),

                  SizedBox(
                    width: double.infinity,
                    child: OutlinedButton.icon(
                      onPressed: () async {
                        try {
                          await _confirmPenaltyPayment(item);
                        } catch (error) {
                          if (mounted)
                            _mobileToast(
                              context,
                              error.toString().replaceFirst('Exception: ', ''),
                              error: true,
                            );
                        }
                      },
                      icon: const Icon(Icons.payments_outlined, size: 16),
                      label: Text(item['status'] == 'payment_submitted' ? 'Confirm payment received' : 'Record cash payment'),
                      style: OutlinedButton.styleFrom(
                        foregroundColor: _mint,
                        side: BorderSide(color: _mint.withOpacity(0.35)),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(13),
                        ),
                      ),
                    ),
                  ),
                ],
              ],
            ),
          );
        },
      ),
    );
  }
}

class _AddPenaltyScreen extends StatefulWidget {
  final String hostelName;

  const _AddPenaltyScreen({required this.hostelName});

  @override
  State<_AddPenaltyScreen> createState() => _AddPenaltyScreenState();
}

class _AddPenaltyScreenState extends State<_AddPenaltyScreen> {
  final _nameCtrl = TextEditingController();

  final _roomCtrl = TextEditingController();

  final _reasonCtrl = TextEditingController();

  final _amountCtrl = TextEditingController();

  bool _loadingStudents = true;
  String? _studentsError;
  List<Map<String, dynamic>> _students = [];
  int? _selectedStudentId;
  DateTime _penaltyDate = DateTime.now();
  bool _reasonTouched = false;
  bool _amountTouched = false;

  @override
  void initState() {
    super.initState();
    _loadStudents();
  }

  Future<void> _loadStudents() async {
    setState(() {
      _loadingStudents = true;
      _studentsError = null;
    });
    try {
      final rows = await Api().getWardenStudents();
      if (!mounted) return;
      setState(() {
        _students = rows
            .whereType<Map>()
            .map((row) => Map<String, dynamic>.from(row))
            .where((student) =>
                student['student_id'] != null &&
                student['name'] != null &&
                '${student['booking_status'] ?? ''}' == 'confirmed' &&
                '${student['floor_label'] ?? ''}'.trim().isNotEmpty &&
                '${student['room_number'] ?? ''}'.trim().isNotEmpty &&
                '${student['bed_number'] ?? ''}'.trim().isNotEmpty)
            .toList();
        _loadingStudents = false;
      });
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _loadingStudents = false;
        _studentsError = error.toString().replaceFirst('Exception: ', '');
      });
    }
  }

  Map<String, dynamic>? get _selectedStudent {
    for (final student in _students) {
      if (int.tryParse('${student['student_id']}') == _selectedStudentId) {
        return student;
      }
    }
    return null;
  }

  String _formatDate(DateTime date) =>
      '${date.day.toString().padLeft(2, '0')}/${date.month.toString().padLeft(2, '0')}/${date.year}';

  String? _reasonError(String value) {
    final reason = value.trim();
    if (reason.isEmpty) return 'Enter the penalty reason.';
    if (reason.length < 3) return 'Reason must contain at least 3 characters.';
    if (!RegExp(r"^[A-Za-z][A-Za-z ,.'()&/-]{2,239}$").hasMatch(reason)) {
      return 'Use English letters and standard punctuation only.';
    }
    return null;
  }

  String? _amountError(String value) {
    if (value.trim().isEmpty) return 'Enter the penalty amount.';
    final amount = int.tryParse(value);
    if (amount == null || amount < 1) return 'Enter a whole amount of at least PKR 1.';
    if (amount > 1000000) return 'Amount cannot be more than PKR 1,000,000.';
    return null;
  }

  Future<void> _pickPenaltyDate() async {
    final picked = await showDatePicker(
      context: context,
      initialDate: _penaltyDate,
      firstDate: DateTime(2010),
      lastDate: DateTime.now(),
      builder: (dialogContext, child) {
        final media = MediaQuery.of(dialogContext);
        // The app is shown in a phone-sized frame on web.  Give Flutter's
        // adaptive date picker that same width so it uses its compact layout.
        return MediaQuery(
          data: media.copyWith(
            size: Size(430, media.size.height),
          ),
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 400),
              child: child!,
            ),
          ),
        );
      },
    );
    if (picked != null && mounted) setState(() => _penaltyDate = picked);
  }

  @override
  void dispose() {
    _nameCtrl.dispose();
    _roomCtrl.dispose();
    _reasonCtrl.dispose();
    _amountCtrl.dispose();
    super.dispose();
  }

  Future<void> _save() async {
    final reason = _reasonCtrl.text.trim();
    final amountText = _amountCtrl.text.trim();
    final amount = int.tryParse(amountText) ?? 0;

    final reasonError = _reasonError(reason);
    final amountError = _amountError(amountText);
    setState(() {
      _reasonTouched = true;
      _amountTouched = true;
    });
    if (_selectedStudentId == null ||
        _selectedStudent == null ||
        reasonError != null ||
        amountError != null) {
      _mobileToast(
        context,
        'Correct the highlighted fields before assigning the penalty.',
        error: true,
      );
      return;
    }

    try {
      await Api().assignPenalty(
        studentId: _selectedStudentId!,
        reason: reason,
        amount: amount.toDouble(),
        penaltyDate: _penaltyDate,
      );
      if (mounted) Navigator.pop(context, <String, dynamic>{'saved': true});
    } catch (error) {
      if (mounted)
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
    }
  }

  @override
  Widget build(BuildContext context) {
    return _WardenPage(
      title: 'Add Penalty',
      hostelName: widget.hostelName,
      child: SingleChildScrollView(
        physics: const BouncingScrollPhysics(),
        padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
        child: _GlassCard(
          child: Column(
            children: [
              if (_loadingStudents)
                const Padding(
                  padding: EdgeInsets.symmetric(vertical: 24),
                  child: CircularProgressIndicator(),
                )
              else if (_studentsError != null)
                Column(
                  children: [
                    Text(
                      _studentsError!,
                      textAlign: TextAlign.center,
                      style: GoogleFonts.dmSans(
                        color: Colors.white70,
                        fontSize: 10,
                      ),
                    ),
                    TextButton.icon(
                      onPressed: _loadStudents,
                      icon: const Icon(Icons.refresh_rounded),
                      label: const Text('Retry'),
                    ),
                  ],
                )
              else ...[
                DropdownButtonFormField<int>(
                  value: _selectedStudentId,
                  isExpanded: true,
                  dropdownColor: const Color(0xFF07393C),
                  iconEnabledColor: _mint,
                  style: GoogleFonts.dmSans(color: Colors.white),
                  hint: Text(
                    'Select registered resident',
                    style: GoogleFonts.dmSans(color: Colors.white70),
                  ),
                  decoration: _inputDecoration(
                    'Registered resident',
                    icon: Icons.person_outline,
                  ),
                  items: _students
                      .map((student) {
                        final id = int.tryParse('${student['student_id']}');
                        if (id == null) return null;
                        return DropdownMenuItem<int>(
                          value: id,
                          child: Text(
                            '${student['name']}',
                            overflow: TextOverflow.ellipsis,
                            style: GoogleFonts.dmSans(color: Colors.white),
                          ),
                        );
                      })
                      .whereType<DropdownMenuItem<int>>()
                      .toList(),
                  onChanged: (studentId) {
                    final student = _students.firstWhere(
                      (item) => int.tryParse('${item['student_id']}') == studentId,
                    );
                    setState(() {
                      _selectedStudentId = studentId;
                      _nameCtrl.text = '${student['name']}';
                      _roomCtrl.text = '${student['room_number']}';
                    });
                  },
                ),

                const SizedBox(height: 10),
                if (_selectedStudent != null)
                  Container(
                    width: double.infinity,
                    padding: const EdgeInsets.all(13),
                    decoration: BoxDecoration(
                      color: _mint.withOpacity(.08),
                      borderRadius: BorderRadius.circular(14),
                      border: Border.all(color: _mint.withOpacity(.3)),
                    ),
                    child: Text(
                      _allocationDetail(
                        floor: _selectedStudent!['floor_label'],
                        room: _selectedStudent!['room_number'],
                        bed: _selectedStudent!['bed_number'],
                      ),
                      style: GoogleFonts.dmSans(
                        color: Colors.white,
                        fontSize: 12,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),

                const SizedBox(height: 10),
              ],

              InkWell(
                onTap: _pickPenaltyDate,
                borderRadius: BorderRadius.circular(14),
                child: InputDecorator(
                  decoration: _inputDecoration(
                    'Penalty date',
                    icon: Icons.calendar_month_outlined,
                  ),
                  child: Text(
                    _formatDate(_penaltyDate),
                    style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w700),
                  ),
                ),
              ),

              const SizedBox(height: 10),

              TextField(
                controller: _reasonCtrl,
                inputFormatters: [
                  FilteringTextInputFormatter.allow(
                    RegExp(r"[A-Za-z ,.'()&/-]"),
                  ),
                  LengthLimitingTextInputFormatter(240),
                ],
                onChanged: (_) => setState(() => _reasonTouched = true),
                style: const TextStyle(color: Colors.white),
                decoration: _inputDecoration(
                  'Penalty reason (3–240 characters)',
                  icon: Icons.gavel_outlined,
                ).copyWith(
                  errorText: _reasonTouched ? _reasonError(_reasonCtrl.text) : null,
                  errorStyle: GoogleFonts.dmSans(color: _red, fontSize: 9),
                ),
              ),

              const SizedBox(height: 10),

              TextField(
                controller: _amountCtrl,
                keyboardType: TextInputType.number,
                inputFormatters: [
                  FilteringTextInputFormatter.digitsOnly,
                  LengthLimitingTextInputFormatter(7),
                ],
                onChanged: (_) => setState(() => _amountTouched = true),
                style: const TextStyle(color: Colors.white),
                decoration: _inputDecoration(
                  'Amount (PKR 1 – PKR 1,000,000)',
                  icon: Icons.payments_outlined,
                ).copyWith(
                  errorText: _amountTouched ? _amountError(_amountCtrl.text) : null,
                  errorStyle: GoogleFonts.dmSans(color: _red, fontSize: 9),
                ),
              ),

              const SizedBox(height: 16),

              _PrimaryButton(
                text: 'Assign Penalty',
                icon: Icons.gavel_rounded,
                onPressed: _save,
              ),
            ],
          ),
        ),
      ),
    );
  }
}

// =============================================================================
// 5. ROOM ALLOCATION
// =============================================================================

class WardenRoomAllocationScreen extends StatefulWidget {
  final String hostelName;

  const WardenRoomAllocationScreen({super.key, required this.hostelName});

  @override
  State<WardenRoomAllocationScreen> createState() =>
      _WardenRoomAllocationScreenState();
}

class _WardenRoomAllocationScreenState
    extends State<WardenRoomAllocationScreen> {
  // Legacy values remain only for backwards-compatible helpers; the Room &
  // Beds UI no longer exposes direct room-change controls.
  String? _selectedAllocation;
  String? _targetFloor;
  String? _targetRoom;
  int? _targetBed;
  List<Map<String, dynamic>> _rooms = [];
  bool _loadingRooms = true;

  @override
  void initState() {
    super.initState();
    _loadRooms();
  }

  Future<void> _loadRooms() async {
    try {
      final rows = await Api().getWardenRooms();
      if (!mounted) return;
      setState(() {
        _rooms = rows.whereType<Map>().map((row) {
          final room = Map<String, dynamic>.from(row);
          final residents = List<dynamic>.from(
            room['students'] as List? ?? const [],
          );
          final names = <String>[];
          final bookingIds = <String, int>{};
          final bedNumbers = <String, String>{};
          for (final rawResident in residents.whereType<Map>()) {
            final resident = Map<String, dynamic>.from(rawResident);
            final name = resident['name']?.toString();
            if (name == null || name.isEmpty) continue;
            names.add(name);
            bookingIds[name] =
                int.tryParse(resident['booking_id'].toString()) ?? 0;
            bedNumbers[name] =
                resident['bed_number']?.toString() ?? '${names.length}';
          }
          return {
            'id': room['id'],
            'room': room['room_number'].toString(),
            'floor': room['floor_label'].toString(),
            'total': int.tryParse(room['capacity'].toString()) ?? 0,
            'students': names,
            'bookingIds': bookingIds,
            'bedNumbers': bedNumbers,
          };
        }).toList();
        _loadingRooms = false;
      });
    } catch (error) {
      if (mounted) setState(() => _loadingRooms = false);
    }
  }

  Future<void> _allocate(Map<String, dynamic> room) async {
    final students = List<String>.from(room['students'] as List);

    final total = room['total'] as int;

    final occupiedBeds = Map<String, String>.from(
      room['bedNumbers'] as Map,
    ).values.map(int.tryParse).whereType<int>().toSet();
    final availableBeds = List<int>.generate(total, (index) => index + 1)
        .where((bed) => !occupiedBeds.contains(bed))
        .toList();

    if (availableBeds.isEmpty) {
      _mobileToast(context, 'This room is already full.', error: true);
      return;
    }

    final result = await Navigator.push<String>(
      context,
      MaterialPageRoute(
        builder: (_) => _AllocateStudentScreen(
          hostelName: widget.hostelName,
          roomId: int.parse(room['id'].toString()),
          roomNumber: room['room'].toString(),
          floorNumber: room['floor'].toString(),
          availableBeds: availableBeds,
        ),
      ),
    );

    if (!mounted || result == null) {
      return;
    }

    await _loadRooms();
    _mobileToast(
      context,
      '$result allocated to Floor ${room['floor']} · Room ${room['room']}.',
    );
  }

  Future<void> _applyRoomChange({bool deallocate = false}) async {
    if (_selectedAllocation == null) return;
    final parts = _selectedAllocation!.split('|');
    final student = parts.last;
    final selectedBed = _targetBed;
    if (!deallocate &&
        (_targetFloor == null || _targetRoom == null || _targetBed == null))
      return;
    final target = deallocate
        ? null
        : _rooms.firstWhere((room) => room['room'].toString() == _targetRoom);
    if (target != null &&
        List<String>.from(target['students'] as List).length >=
            (target['total'] as int) &&
        parts.first != _targetRoom) {
      _mobileToast(context, 'The selected room is already full.', error: true);
      return;
    }
    final source = _rooms.firstWhere(
      (room) => room['room'].toString() == parts.first,
    );
    final bookingIds = Map<String, int>.from(source['bookingIds'] as Map);
    final bookingId = bookingIds[student];
    final targetRoomId = target == null
        ? null
        : int.tryParse(target['id'].toString());
    if (bookingId == null ||
        bookingId == 0 ||
        (!deallocate && targetRoomId == null)) {
      _mobileToast(
        context,
        'This allocation is missing its saved booking record.',
        error: true,
      );
      return;
    }
    try {
      if (deallocate) {
        await Api().deallocateBookingRoom(bookingId);
      } else {
        await Api().changeBookingAllocation(
          bookingId: bookingId,
          roomId: targetRoomId!,
          bedNumber: selectedBed.toString(),
        );
      }
      if (!mounted) return;
      setState(() {
        _selectedAllocation = null;
        _targetFloor = null;
        _targetRoom = null;
        _targetBed = null;
      });
      await _loadRooms();
      if (!mounted) return;
      _mobileToast(
        context,
        deallocate
            ? '$student has been deallocated. Their previous bed is now free.'
            : '$student moved to Floor ${target!['floor']} · Room ${target['room']} · Bed $selectedBed.',
      );
    } catch (error) {
      if (mounted)
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
    }
  }

  Widget _buildInlineChangeForm() {
    final parts = _selectedAllocation!.split('|');
    final student = parts.last;
    final floorRooms = _rooms
        .where((room) => room['floor'].toString() == _targetFloor)
        .toList();
    final selectedRoom = _rooms.firstWhere(
      (room) => room['room'].toString() == _targetRoom,
    );
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
      child: _GlassCard(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'Change allocation for $student',
              style: GoogleFonts.dmSans(
                color: Colors.white,
                fontWeight: FontWeight.w800,
                fontSize: 13,
              ),
            ),
            const SizedBox(height: 4),
            Text(
              'Choose the new Floor, Room and Bed, then update.',
              style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 9),
            ),
            const SizedBox(height: 12),
            DropdownButtonFormField<String>(
              value: _targetFloor,
              dropdownColor: const Color(0xFF07393C),
              style: const TextStyle(color: Colors.white),
              decoration: _inputDecoration(
                'Floor',
                icon: Icons.layers_outlined,
              ),
              items: _rooms
                  .map((room) => room['floor'].toString())
                  .toSet()
                  .map(
                    (floor) => DropdownMenuItem(
                      value: floor,
                      child: Text('Floor $floor'),
                    ),
                  )
                  .toList(),
              onChanged: (floor) => setState(() {
                _targetFloor = floor;
                _targetRoom = _rooms
                    .firstWhere(
                      (room) => room['floor'].toString() == floor,
                    )['room']
                    .toString();
                _targetBed = 1;
              }),
            ),
            const SizedBox(height: 9),
            DropdownButtonFormField<String>(
              value: _targetRoom,
              dropdownColor: const Color(0xFF07393C),
              style: const TextStyle(color: Colors.white),
              decoration: _inputDecoration(
                'Room number',
                icon: Icons.meeting_room_outlined,
              ),
              items: floorRooms
                  .map(
                    (room) => DropdownMenuItem(
                      value: room['room'].toString(),
                      child: Text('Room ${room['room']}'),
                    ),
                  )
                  .toList(),
              onChanged: (room) => setState(() {
                _targetRoom = room;
                _targetBed = 1;
              }),
            ),
            const SizedBox(height: 9),
            DropdownButtonFormField<int>(
              value: _targetBed,
              dropdownColor: const Color(0xFF07393C),
              style: const TextStyle(color: Colors.white),
              decoration: _inputDecoration(
                'Bed number',
                icon: Icons.bed_outlined,
              ),
              items: List.generate(
                selectedRoom['total'] as int,
                (index) => DropdownMenuItem(
                  value: index + 1,
                  child: Text('Bed ${index + 1}'),
                ),
              ),
              onChanged: (bed) => setState(() => _targetBed = bed),
            ),
            const SizedBox(height: 13),
            _PrimaryButton(
              text: 'Update Room & Bed',
              icon: Icons.save_rounded,
              onPressed: _applyRoomChange,
            ),
            const SizedBox(height: 8),
            SizedBox(
              width: double.infinity,
              child: OutlinedButton.icon(
                onPressed: () => _applyRoomChange(deallocate: true),
                icon: const Icon(Icons.person_remove_outlined),
                label: const Text('Deallocate resident'),
                style: OutlinedButton.styleFrom(
                  foregroundColor: _red,
                  side: const BorderSide(color: _red),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildAllocatedStudentsList() {
    final allocations = <Map<String, dynamic>>[];
    for (final room in _rooms) {
      final students = List<String>.from(room['students'] as List);
      for (var index = 0; index < students.length; index++) {
        allocations.add({
          'name': students[index],
          'floor': room['floor'].toString(),
          'room': room['room'].toString(),
          'bed':
              Map<String, String>.from(
                room['bedNumbers'] as Map,
              )[students[index]] ??
              '${index + 1}',
        });
      }
    }
    return ListView.separated(
      physics: const BouncingScrollPhysics(),
      padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
      itemCount: allocations.length,
      separatorBuilder: (_, __) => const SizedBox(height: 9),
      itemBuilder: (_, index) {
        final allocation = allocations[index];
        final name = allocation['name'].toString();
        return InkWell(
          onTap: null,
          borderRadius: BorderRadius.circular(20),
          child: _GlassCard(
            child: Row(
              children: [
                CircleAvatar(
                  radius: 22,
                  backgroundColor: _teal.withOpacity(0.20),
                  child: Text(
                    name[0].toUpperCase(),
                    style: GoogleFonts.dmSans(
                      color: _mint,
                      fontWeight: FontWeight.w800,
                    ),
                  ),
                ),
                const SizedBox(width: 11),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        name,
                        style: GoogleFonts.dmSans(
                          color: Colors.white,
                          fontWeight: FontWeight.w800,
                        ),
                      ),
                      const SizedBox(height: 4),
                      Text(
                        'Floor ${allocation['floor']} · Room ${allocation['room']} · Bed ${allocation['bed']}',
                        style: GoogleFonts.dmSans(color: _mint, fontSize: 9),
                      ),
                      const SizedBox(height: 3),
                      Text(
                        'Room changes are handled through resident requests.',
                        style: GoogleFonts.dmSans(
                          color: Colors.white.withOpacity(0.5),
                          fontSize: 9,
                        ),
                      ),
                    ],
                  ),
                ),
                Icon(Icons.edit_outlined, color: _mint, size: 19),
              ],
            ),
          ),
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    return _WardenPage(
      title: 'Room & Beds',
      hostelName: widget.hostelName,
      child: Column(
        children: [
          // 10.38: room/bed change requests now live inside Rooms & Beds.
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 4, 16, 10),
            child: _GlassCard(
              child: InkWell(
                borderRadius: BorderRadius.circular(16),
                onTap: () async {
                  await Navigator.push(
                    context,
                    MaterialPageRoute(builder: (_) => WardenRoomChangeRequestsScreen(hostelName: widget.hostelName)),
                  );
                  if (mounted) _loadRooms();
                },
                child: Row(children: [
                  Container(
                    width: 44,
                    height: 44,
                    decoration: BoxDecoration(color: _mint.withOpacity(0.15), borderRadius: BorderRadius.circular(13)),
                    child: Icon(Icons.swap_horiz_rounded, color: _mint),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                      Text('Room / bed change requests', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 15)),
                      const SizedBox(height: 2),
                      Text("Review residents' requests and move them to the bed they asked for", style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 12.5)),
                    ]),
                  ),
                  const Icon(Icons.chevron_right_rounded, color: Colors.white70),
                ]),
              ),
            ),
          ),
          Expanded(
            child: _loadingRooms
                ? const Center(child: CircularProgressIndicator())
                : ListView.separated(
                    physics: const BouncingScrollPhysics(),
                    padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
                    itemCount: _rooms.length,
                    separatorBuilder: (_, __) => const SizedBox(height: 9),
                    itemBuilder: (_, index) {
                      final room = _rooms[index];

                      final total = room['total'] as int;

                      final students = List<String>.from(
                        room['students'] as List,
                      );

                      final free = total - students.length;

                      return _GlassCard(
                        child: Column(
                          children: [
                            Row(
                              children: [
                                Container(
                                  width: 44,
                                  height: 44,
                                  decoration: BoxDecoration(
                                    color: _purple.withOpacity(0.15),
                                    borderRadius: BorderRadius.circular(13),
                                  ),
                                  child: const Icon(
                                    Icons.meeting_room_rounded,
                                    color: _purple,
                                  ),
                                ),

                                const SizedBox(width: 11),

                                Expanded(
                                  child: Column(
                                    crossAxisAlignment:
                                        CrossAxisAlignment.start,
                                    children: [
                                      Text(
                                        'Room ${room['room']}',
                                        style: GoogleFonts.dmSans(
                                          color: Colors.white,
                                          fontWeight: FontWeight.w800,
                                        ),
                                      ),
                                      const SizedBox(height: 2),
                                      Text(
                                        'Floor ${room['floor']} · ${students.length} / $total occupied',
                                        style: GoogleFonts.dmSans(
                                          color: Colors.white.withOpacity(0.5),
                                          fontSize: 9,
                                        ),
                                      ),
                                      Text(
                                        'Beds: ${students.length} / $total occupied',
                                        style: GoogleFonts.dmSans(
                                          color: Colors.white.withOpacity(0.5),
                                          fontSize: 9,
                                        ),
                                      ),
                                    ],
                                  ),
                                ),

                                Container(
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 9,
                                    vertical: 5,
                                  ),
                                  decoration: BoxDecoration(
                                    color: free == 0
                                        ? _red.withOpacity(0.15)
                                        : _green.withOpacity(0.15),
                                    borderRadius: BorderRadius.circular(10),
                                  ),
                                  child: Text(
                                    free == 0 ? 'Full' : '$free free',
                                    style: GoogleFonts.dmSans(
                                      color: free == 0 ? _red : _green,
                                      fontSize: 8,
                                      fontWeight: FontWeight.w800,
                                    ),
                                  ),
                                ),
                              ],
                            ),

                            if (students.isNotEmpty) ...[
                              const SizedBox(height: 10),

                              Align(
                                alignment: Alignment.centerLeft,
                                child: Wrap(
                                  spacing: 6,
                                  runSpacing: 6,
                                  children: students
                                      .map(
                                        (name) => InkWell(
                                          onTap: null,
                                          borderRadius: BorderRadius.circular(
                                            10,
                                          ),
                                          child: Container(
                                            padding: const EdgeInsets.symmetric(
                                              horizontal: 8,
                                              vertical: 5,
                                            ),
                                            decoration: BoxDecoration(
                                              color: Colors.white.withOpacity(
                                                0.06,
                                              ),
                                              borderRadius:
                                                  BorderRadius.circular(10),
                                            ),
                                            child: Text(
                                              name,
                                              style: GoogleFonts.dmSans(
                                                color: _mint,
                                                fontSize: 8,
                                              ),
                                            ),
                                          ),
                                        ),
                                      )
                                      .toList(),
                                ),
                              ),
                            ],

                            if (free > 0) ...[
                              const SizedBox(height: 10),

                              SizedBox(
                                width: double.infinity,
                                child: OutlinedButton.icon(
                                  onPressed: () {
                                    _allocate(room);
                                  },
                                  icon: const Icon(
                                    Icons.person_add_alt_rounded,
                                    size: 17,
                                  ),
                                  label: const Text('Allocate Resident'),
                                  style: OutlinedButton.styleFrom(
                                    foregroundColor: _mint,
                                    side: BorderSide(
                                      color: _mint.withOpacity(0.35),
                                    ),
                                    shape: RoundedRectangleBorder(
                                      borderRadius: BorderRadius.circular(13),
                                    ),
                                  ),
                                ),
                              ),
                            ],
                          ],
                        ),
                      );
                    },
                  ),
          ),
        ],
      ),
    );
  }
}

class _ChangeAllocationScreen extends StatefulWidget {
  final String hostelName;
  final String studentName;
  final String currentFloor;
  final String currentRoom;
  final List<Map<String, dynamic>> rooms;
  const _ChangeAllocationScreen({
    required this.hostelName,
    required this.studentName,
    required this.currentFloor,
    required this.currentRoom,
    required this.rooms,
  });
  @override
  State<_ChangeAllocationScreen> createState() =>
      _ChangeAllocationScreenState();
}

class _ChangeAllocationScreenState extends State<_ChangeAllocationScreen> {
  late String _floor;
  late String _room;
  int _bed = 1;
  @override
  void initState() {
    super.initState();
    _floor = widget.currentFloor;
    _room = widget.currentRoom;
  }

  List<Map<String, dynamic>> get _floorRooms =>
      widget.rooms.where((room) => room['floor'].toString() == _floor).toList();
  Map<String, dynamic> get _selectedRoom =>
      widget.rooms.firstWhere((room) => room['room'].toString() == _room);
  @override
  Widget build(BuildContext context) => _WardenPage(
    title: 'Change Room/Bed',
    hostelName: widget.hostelName,
    child: SingleChildScrollView(
      padding: const EdgeInsets.fromLTRB(16, 4, 16, 80),
      child: _GlassCard(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              widget.studentName,
              style: GoogleFonts.dmSans(
                color: Colors.white,
                fontWeight: FontWeight.w800,
                fontSize: 18,
              ),
            ),
            const SizedBox(height: 4),
            Text(
              'Currently: Floor ${widget.currentFloor} · Room ${widget.currentRoom}',
              style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 10),
            ),
            const SizedBox(height: 18),
            DropdownButtonFormField<String>(
              value: _floor,
              dropdownColor: const Color(0xFF07393C),
              style: const TextStyle(color: Colors.white),
              decoration: _inputDecoration(
                'Floor',
                icon: Icons.layers_outlined,
              ),
              items: widget.rooms
                  .map((r) => r['floor'].toString())
                  .toSet()
                  .map(
                    (f) => DropdownMenuItem(value: f, child: Text('Floor $f')),
                  )
                  .toList(),
              onChanged: (v) => setState(() {
                _floor = v!;
                _room = _floorRooms.first['room'].toString();
                _bed = 1;
              }),
            ),
            const SizedBox(height: 10),
            DropdownButtonFormField<String>(
              value: _room,
              dropdownColor: const Color(0xFF07393C),
              style: const TextStyle(color: Colors.white),
              decoration: _inputDecoration(
                'Room',
                icon: Icons.meeting_room_outlined,
              ),
              items: _floorRooms
                  .map(
                    (r) => DropdownMenuItem(
                      value: r['room'].toString(),
                      child: Text('Room ${r['room']}'),
                    ),
                  )
                  .toList(),
              onChanged: (v) => setState(() {
                _room = v!;
                _bed = 1;
              }),
            ),
            const SizedBox(height: 10),
            DropdownButtonFormField<int>(
              value: _bed,
              dropdownColor: const Color(0xFF07393C),
              style: const TextStyle(color: Colors.white),
              decoration: _inputDecoration(
                'Bed number',
                icon: Icons.bed_outlined,
              ),
              items: List.generate(
                _selectedRoom['total'] as int,
                (i) =>
                    DropdownMenuItem(value: i + 1, child: Text('Bed ${i + 1}')),
              ),
              onChanged: (v) => setState(() => _bed = v!),
            ),
            const SizedBox(height: 18),
            _PrimaryButton(
              text: 'Update Room & Bed',
              icon: Icons.save_rounded,
              onPressed: () => Navigator.pop(context, {
                'floor': _floor,
                'room': _room,
                'bed': _bed,
              }),
            ),
            const SizedBox(height: 10),
            SizedBox(
              width: double.infinity,
              child: OutlinedButton.icon(
                onPressed: () => Navigator.pop(context, {'deallocated': true}),
                icon: const Icon(Icons.person_remove_outlined),
                label: const Text('Deallocate resident'),
                style: OutlinedButton.styleFrom(
                  foregroundColor: _red,
                  side: const BorderSide(color: _red),
                ),
              ),
            ),
          ],
        ),
      ),
    ),
  );
}

class _AllocateStudentScreen extends StatefulWidget {
  final String hostelName;
  final int roomId;
  final String roomNumber;
  final String floorNumber;
  final List<int> availableBeds;

  const _AllocateStudentScreen({
    required this.hostelName,
    required this.roomId,
    required this.roomNumber,
    required this.floorNumber,
    required this.availableBeds,
  });

  @override
  State<_AllocateStudentScreen> createState() => _AllocateStudentScreenState();
}

class _AllocateStudentScreenState extends State<_AllocateStudentScreen> {
  final _studentCtrl = TextEditingController();

  bool _loadingStudents = true;
  String? _studentsError;
  List<Map<String, dynamic>> _students = [];
  int? _selectedStudentId;
  int? _selectedBookingId;

  late int _bed;

  @override
  void initState() {
    super.initState();
    _bed = widget.availableBeds.first;
    _loadStudents();
  }

  Future<void> _loadStudents() async {
    setState(() {
      _loadingStudents = true;
      _studentsError = null;
    });
    try {
      final rows = await Api().getWardenUnallocatedStudents();
      if (!mounted) return;
      setState(() {
        _students = rows
            .whereType<Map>()
            .map((row) => Map<String, dynamic>.from(row))
            .where(
              (student) =>
                  student['student_id'] != null &&
                  student['booking_id'] != null &&
                  student['name'] != null,
            )
            .toList();
        _loadingStudents = false;
      });
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _loadingStudents = false;
        _studentsError = error.toString().replaceFirst('Exception: ', '');
      });
    }
  }

  @override
  void dispose() {
    _studentCtrl.dispose();
    super.dispose();
  }

  Future<void> _save() async {
    if (_selectedStudentId == null ||
        _selectedBookingId == null ||
        _studentCtrl.text.trim().isEmpty) {
      _mobileToast(context, 'Select a resident.', error: true);
      return;
    }
    try {
      await Api().changeBookingAllocation(
        bookingId: _selectedBookingId!,
        roomId: widget.roomId,
        bedNumber: _bed.toString(),
      );
      if (mounted) Navigator.pop(context, _studentCtrl.text.trim());
    } catch (error) {
      if (mounted) {
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return _WardenPage(
      title: 'Allocate • Floor ${widget.floorNumber}',
      hostelName: widget.hostelName,
      child: SingleChildScrollView(
        physics: const BouncingScrollPhysics(),
        padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
        child: _GlassCard(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                'Floor ${widget.floorNumber} · Room ${widget.roomNumber} · Bed $_bed',
                style: GoogleFonts.dmSans(
                  color: _mint,
                  fontSize: 10,
                  fontWeight: FontWeight.w700,
                ),
              ),
              const SizedBox(height: 12),
              if (_loadingStudents)
                const Padding(
                  padding: EdgeInsets.symmetric(vertical: 22),
                  child: Center(child: CircularProgressIndicator()),
                )
              else if (_studentsError != null)
                Column(
                  children: [
                    Text(
                      _studentsError!,
                      textAlign: TextAlign.center,
                      style: GoogleFonts.dmSans(
                        color: Colors.white70,
                        fontSize: 10,
                      ),
                    ),
                    TextButton.icon(
                      onPressed: _loadStudents,
                      icon: const Icon(Icons.refresh_rounded),
                      label: const Text('Retry'),
                    ),
                  ],
                )
              else
                DropdownButtonFormField<int>(
                  value: _selectedStudentId,
                  isExpanded: true,
                  dropdownColor: const Color(0xFF07393C),
                  iconEnabledColor: _mint,
                  style: GoogleFonts.dmSans(color: Colors.white),
                  hint: Text(
                    'Resident name',
                    style: GoogleFonts.dmSans(color: Colors.white70),
                  ),
                  decoration: _inputDecoration(
                    'Resident name',
                    icon: Icons.person_outline,
                  ),
                  items: _students.map((student) {
                    final id = int.tryParse('${student['student_id']}');
                    return DropdownMenuItem<int>(
                      value: id,
                      child: Text(
                        '${student['name']}',
                        style: GoogleFonts.dmSans(color: Colors.white),
                      ),
                    );
                  }).toList(),
                  onChanged: (studentId) {
                    final student = _students.firstWhere(
                      (item) =>
                          int.tryParse('${item['student_id']}') == studentId,
                    );
                    setState(() {
                      _selectedStudentId = studentId;
                      _selectedBookingId =
                          int.tryParse('${student['booking_id']}');
                      _studentCtrl.text = '${student['name']}';
                    });
                  },
                ),

              const SizedBox(height: 12),

              DropdownButtonFormField<int>(
                value: _bed,
                dropdownColor: const Color(0xFF082F31),
                style: GoogleFonts.dmSans(color: Colors.white),
                decoration: _inputDecoration(
                  'Select bed',
                  icon: Icons.bed_outlined,
                ),
                items: widget.availableBeds
                    .map(
                      (bed) => DropdownMenuItem(
                        value: bed,
                        child: Text('Bed $bed'),
                      ),
                    )
                    .toList(),
                onChanged: (value) {
                  if (value != null) {
                    setState(() {
                      _bed = value;
                    });
                  }
                },
              ),

              const SizedBox(height: 16),

              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: _teal.withOpacity(0.10),
                  borderRadius: BorderRadius.circular(14),
                ),
                child: Text(
                  'Only confirmed residents who do not yet have a room and bed are listed here.',
                  style: GoogleFonts.dmSans(
                    color: Colors.white.withOpacity(0.68),
                    fontSize: 9,
                    height: 1.45,
                  ),
                ),
              ),

              const SizedBox(height: 16),

              // Round 18: a smaller button, centred.
              Center(
                child: SizedBox(
                  width: 280,
                  child: _PrimaryButton(
                    text: 'Allocate Room & Bed',
                    icon: Icons.meeting_room_rounded,
                    onPressed: _save,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

// =============================================================================
// 6. STUDENTS & PARENTS
// =============================================================================

class WardenStudentDetailsScreen extends StatefulWidget {
  final String hostelName;

  const WardenStudentDetailsScreen({super.key, required this.hostelName});

  @override
  State<WardenStudentDetailsScreen> createState() =>
      _WardenStudentDetailsScreenState();
}

class _WardenStudentDetailsScreenState
    extends State<WardenStudentDetailsScreen> {
  List<Map<String, dynamic>> _students = [];
  bool _loading = true;
  // Round 18: search by name and filter by floor / room.
  final _searchCtrl = TextEditingController();
  String? _floorFilter;
  String? _roomFilter;

  @override
  void dispose() {
    _searchCtrl.dispose();
    super.dispose();
  }

  String _floorOf(Map<String, dynamic> s) => '${s['floor_label'] ?? ''}'.trim();
  String _roomOf(Map<String, dynamic> s) => '${s['room_number'] ?? ''}'.trim();
  List<String> get _floors => (_students.map(_floorOf).where((v) => v.isNotEmpty).toSet().toList()..sort());
  List<String> get _rooms => (_students
      .where((s) => _floorFilter == null || _floorOf(s) == _floorFilter)
      .map(_roomOf)
      .where((v) => v.isNotEmpty)
      .toSet()
      .toList()..sort());
  List<Map<String, dynamic>> get _shownStudents {
    final q = _searchCtrl.text.trim().toLowerCase();
    return _students.where((s) =>
        (_floorFilter == null || _floorOf(s) == _floorFilter) &&
        (_roomFilter == null || _roomOf(s) == _roomFilter) &&
        (q.isEmpty || '${s['name'] ?? ''}'.toLowerCase().contains(q))).toList();
  }

  Widget _locationDropdown({required String? value, required String label, required List<String> values, required ValueChanged<String?> onChanged}) => DropdownButtonFormField<String>(
        initialValue: values.contains(value) ? value : null,
        isExpanded: true,
        dropdownColor: const Color(0xFF063E40),
        style: GoogleFonts.dmSans(color: Colors.white, fontSize: 10, fontWeight: FontWeight.w700),
        decoration: _inputDecoration(label, icon: Icons.layers_outlined).copyWith(contentPadding: const EdgeInsets.symmetric(horizontal: 10, vertical: 2)),
        iconEnabledColor: _mint,
        items: [
          DropdownMenuItem<String>(value: null, child: Text(label)),
          ...values.map((entry) => DropdownMenuItem<String>(value: entry, child: Text(entry, overflow: TextOverflow.ellipsis))),
        ],
        onChanged: onChanged,
      );

  @override
  void initState() {
    super.initState();
    _loadStudents();
  }

  Future<void> _loadStudents() async {
    try {
      final rows = await Api().getWardenStudents();
      if (!mounted) return;
      setState(() {
        _students = rows
            .whereType<Map>()
            .map((row) => Map<String, dynamic>.from(row))
            .toList();
        _loading = false;
      });
    } catch (error) {
      if (mounted) setState(() => _loading = false);
    }
  }

  Future<void> _openDetails(Map<String, dynamic> student) async {
    final result = await Navigator.push<bool>(
      context,
      MaterialPageRoute(
        builder: (_) => WardenStudentEditScreen(
          hostelName: widget.hostelName,
          student: Map<String, dynamic>.from(student),
        ),
      ),
    );

    if (!mounted || result != true) {
      return;
    }
    await _loadStudents();
  }

  Future<void> _addStudent() async {
    final saved = await Navigator.push<bool>(
      context,
      MaterialPageRoute(
        builder: (_) => WardenStudentEditScreen(
          hostelName: widget.hostelName,
          student: const {},
          isNew: true,
        ),
      ),
    );
    if (saved == true && mounted) await _loadStudents();
  }

  @override
  Widget build(BuildContext context) {
    return _WardenPage(
      title: 'Residents & Guardians',
      hostelName: widget.hostelName,
      child: _loading
          ? const Center(child: CircularProgressIndicator())
          : ListView.separated(
              physics: const BouncingScrollPhysics(),
              padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
              itemCount: _shownStudents.length + 2,
              separatorBuilder: (_, __) => const SizedBox(height: 9),
              itemBuilder: (_, index) {
                if (index == 0) {
                  // Centred and kept to a fixed width so it sits inside the column.
                  return Center(
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(maxWidth: 440),
                      child: _PrimaryButton(
                        text: 'Add New Resident',
                        icon: Icons.person_add_alt_1_rounded,
                        onPressed: _addStudent,
                      ),
                    ),
                  );
                }
                if (index == 1) {
                  return Column(children: [
                    TextField(
                      controller: _searchCtrl,
                      onChanged: (_) => setState(() {}),
                      style: const TextStyle(color: Colors.white),
                      decoration: _inputDecoration('Search by resident name', icon: Icons.search_rounded),
                    ),
                    const SizedBox(height: 8),
                    Row(children: [
                      Expanded(child: _locationDropdown(
                        value: _floorFilter,
                        label: 'All floors',
                        values: _floors,
                        onChanged: (v) => setState(() {
                          _floorFilter = v;
                          _roomFilter = null;
                        }),
                      )),
                      const SizedBox(width: 8),
                      Expanded(child: _locationDropdown(
                        value: _roomFilter,
                        label: 'All rooms',
                        values: _rooms,
                        onChanged: (v) => setState(() => _roomFilter = v),
                      )),
                    ]),
                    if (_shownStudents.isEmpty)
                      Padding(
                        padding: const EdgeInsets.only(top: 18),
                        child: Text('No residents match the search or filters.', style: GoogleFonts.dmSans(color: Colors.white60, fontSize: 12)),
                      ),
                  ]);
                }
                final student = _shownStudents[index - 2];

                final name = student['name'] ?? '';

                return InkWell(
                  onTap: () {
                    _openDetails(student);
                  },
                  borderRadius: BorderRadius.circular(20),
                  child: _GlassCard(
                    child: Row(
                      children: [
                        CircleAvatar(
                          radius: 22,
                          backgroundColor: _teal.withOpacity(0.20),
                          child: Text(
                            name.isEmpty ? 'S' : name[0].toUpperCase(),
                            style: GoogleFonts.dmSans(
                              color: _mint,
                              fontWeight: FontWeight.w800,
                            ),
                          ),
                        ),

                        const SizedBox(width: 11),

                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                name,
                                style: GoogleFonts.dmSans(
                                  color: Colors.white,
                                  fontWeight: FontWeight.w800,
                                ),
                              ),
                              const SizedBox(height: 2),
                              Text(
                                _allocationDetail(
                                  floor: student['floor_label'],
                                  room: student['room_number'],
                                  bed: student['bed_number'],
                                ),
                                style: GoogleFonts.dmSans(
                                  color: _mint,
                                  fontSize: 9,
                                ),
                              ),
                              const SizedBox(height: 4),
                              Text(
                                student['guardian_name'] == null ||
                                        student['guardian_name']
                                            .toString()
                                            .isEmpty
                                    ? 'Guardian details not added'
                                    : 'Guardian: ${student['guardian_name']}',
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: GoogleFonts.dmSans(
                                  color: Colors.white.withOpacity(0.5),
                                  fontSize: 9,
                                ),
                              ),
                            ],
                          ),
                        ),

                        Column(
                          children: [
                            Icon(Icons.edit_outlined, color: _mint, size: 18),
                            const SizedBox(height: 3),
                            Text(
                              'View / Edit',
                              style: GoogleFonts.dmSans(
                                color: _mint,
                                fontSize: 7,
                              ),
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
                );
              },
            ),
    );
  }
}

class WardenStudentEditScreen extends StatefulWidget {
  final String hostelName;
  final Map<String, dynamic> student;
  final bool isNew;

  const WardenStudentEditScreen({
    super.key,
    required this.hostelName,
    required this.student,
    this.isNew = false,
  });

  @override
  State<WardenStudentEditScreen> createState() =>
      _WardenStudentEditScreenState();
}

class _WardenStudentEditScreenState extends State<WardenStudentEditScreen> {
  final _formKey = GlobalKey<FormState>();
  late final TextEditingController _nameCtrl;

  late final TextEditingController _roomCtrl;

  late final TextEditingController _phoneCtrl;

  late final TextEditingController _parentCtrl;

  late final TextEditingController _parentPhoneCtrl;
  late final TextEditingController _emailCtrl;
  late final TextEditingController _cnicCtrl;
  late final TextEditingController _addressCtrl;
  late final TextEditingController _cityCtrl;
  late final TextEditingController _instituteCtrl;
  late final TextEditingController _departmentCtrl;
  late final TextEditingController _admissionDateCtrl;
  late final TextEditingController _joiningDateCtrl;
  late final TextEditingController _relationshipCtrl;
  late final TextEditingController _parentEmailCtrl;
  late final TextEditingController _parentAddressCtrl;
  late final TextEditingController _parentCnicCtrl;
  late final TextEditingController _parentCityCtrl;
  bool _saving = false;

  @override
  void initState() {
    super.initState();

    _nameCtrl = TextEditingController(text: widget.student['name'] ?? '');

    _roomCtrl = TextEditingController(text: widget.student['room'] ?? '');

    _phoneCtrl = TextEditingController(text: widget.student['phone'] ?? '');

    _parentCtrl = TextEditingController(
      text: widget.student['guardian_name']?.toString() ?? '',
    );

    _parentPhoneCtrl = TextEditingController(
      text: widget.student['guardian_phone']?.toString() ?? '',
    );
    _emailCtrl = TextEditingController(
      text: widget.student['personal_email']?.toString() ?? '',
    );
    _cnicCtrl = TextEditingController(
      text: widget.student['cnic']?.toString() ?? '',
    );
    _addressCtrl = TextEditingController(
      text: widget.student['address']?.toString() ?? '',
    );
    _cityCtrl = TextEditingController(text: widget.student['student_city']?.toString() ?? '');
    _instituteCtrl = TextEditingController(text: widget.student['institute']?.toString() ?? '');
    _departmentCtrl = TextEditingController(text: widget.student['department']?.toString() ?? '');
    _admissionDateCtrl = TextEditingController(text: widget.student['admission_date']?.toString().split('T').first ?? '');
    _joiningDateCtrl = TextEditingController(text: widget.student['planned_joining_date']?.toString().split('T').first ?? '');
    _relationshipCtrl = TextEditingController(
      text: widget.student['guardian_relationship']?.toString() ?? '',
    );
    _parentEmailCtrl = TextEditingController(
      text: widget.student['guardian_email']?.toString() ?? '',
    );
    _parentAddressCtrl = TextEditingController(
      text: widget.student['guardian_address']?.toString() ?? '',
    );
    _parentCnicCtrl = TextEditingController(text: widget.student['guardian_cnic']?.toString() ?? '');
    _parentCityCtrl = TextEditingController(text: widget.student['guardian_city']?.toString() ?? '');
  }

  @override
  void dispose() {
    _nameCtrl.dispose();
    _roomCtrl.dispose();
    _phoneCtrl.dispose();
    _parentCtrl.dispose();
    _parentPhoneCtrl.dispose();
    _emailCtrl.dispose();
    _cnicCtrl.dispose();
    _addressCtrl.dispose();
    _cityCtrl.dispose();
    _instituteCtrl.dispose();
    _departmentCtrl.dispose();
    _admissionDateCtrl.dispose();
    _joiningDateCtrl.dispose();
    _relationshipCtrl.dispose();
    _parentEmailCtrl.dispose();
    _parentAddressCtrl.dispose();
    _parentCnicCtrl.dispose();
    _parentCityCtrl.dispose();

    super.dispose();
  }

  Future<void> _save() async {
    // Use the same Form validation flow as the owner screens. This displays
    // every field-level message and prevents submission until it is corrected.
    if (!(_formKey.currentState?.validate() ?? false)) {
      _mobileToast(context, 'Please correct the highlighted fields.', error: true);
      return;
    }
    final phoneOk = RegExp(r'^03\d{9}$');
    final cnicOk = RegExp(r'^\d{13}$');
    final emailOk = RegExp(r'^[^\s@]+@[^\s@]+\.[^\s@]+$');
    final datesOk = (String value) => value.isEmpty || RegExp(r'^\d{4}-\d{2}-\d{2}$').hasMatch(value);
    if (_nameCtrl.text.trim().isEmpty ||
        (_emailCtrl.text.trim().isNotEmpty && !emailOk.hasMatch(_emailCtrl.text.trim())) ||
        !phoneOk.hasMatch(_phoneCtrl.text.trim()) ||
        !cnicOk.hasMatch(_cnicCtrl.text.trim()) ||
        _parentCtrl.text.trim().isEmpty || _relationshipCtrl.text.trim().isEmpty ||
        !phoneOk.hasMatch(_parentPhoneCtrl.text.trim()) ||
        (_parentEmailCtrl.text.trim().isNotEmpty && !emailOk.hasMatch(_parentEmailCtrl.text.trim())) ||
        (_parentCnicCtrl.text.trim().isNotEmpty && !cnicOk.hasMatch(_parentCnicCtrl.text.trim())) ||
        !datesOk(_admissionDateCtrl.text.trim()) || !datesOk(_joiningDateCtrl.text.trim())) {
      _mobileToast(
        context,
        'Enter the required names, phone numbers and resident CNIC. Optional emails must be valid; dates use YYYY-MM-DD.',
        error: true,
      );
      return;
    }
    setState(() => _saving = true);
    final payload = <String, dynamic>{
      'name': _nameCtrl.text.trim(),
      'personal_email': _emailCtrl.text.trim(),
      'phone': _phoneCtrl.text.trim(),
      'cnic': _cnicCtrl.text.trim(),
      'address': _addressCtrl.text.trim(),
      'student_city': _cityCtrl.text.trim(),
      'institute': _instituteCtrl.text.trim(),
      'department': _departmentCtrl.text.trim(),
      'admission_date': _admissionDateCtrl.text.trim(),
      'planned_joining_date': _joiningDateCtrl.text.trim(),
      'guardian_name': _parentCtrl.text.trim(),
      'guardian_relationship': _relationshipCtrl.text.trim(),
      'guardian_phone': _parentPhoneCtrl.text.trim(),
      'guardian_email': _parentEmailCtrl.text.trim(),
      'guardian_address': _parentAddressCtrl.text.trim(),
      'guardian_cnic': _parentCnicCtrl.text.trim(),
      'guardian_city': _parentCityCtrl.text.trim(),
    };
    try {
      if (widget.isNew) {
        final created = await Api().createWardenStudent(payload);
        if (!mounted) return;
        final temp = created['temporary_password']?.toString() ?? '';
        _mobileToast(
          context,
          temp.isEmpty
              ? 'Resident record created.'
              : 'Resident created. Temporary password: $temp',
        );
      } else {
        final id = int.tryParse(widget.student['id'].toString());
        if (id == null) throw Exception('Resident ID is missing');
        await Api().updateWardenStudent(id, payload);
      }
      if (mounted) Navigator.pop(context, true);
    } catch (error) {
      if (mounted)
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
    } finally {
      if (mounted) setState(() => _saving = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return _WardenPage(
      title: widget.isNew
          ? 'Add Resident & Guardian'
          : 'Resident & Guardian Details',
      hostelName: widget.hostelName,
      child: SingleChildScrollView(
        physics: const BouncingScrollPhysics(),
        padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
        child: _GlassCard(
          child: Form(
            key: _formKey,
            child: Column(
            children: [
              // 16.x: CNIC pictures the student and their parents uploaded.
              if (!widget.isNew && int.tryParse('${widget.student['id'] ?? widget.student['student_id'] ?? ''}') != null) ...[
                Align(
                  alignment: Alignment.centerLeft,
                  child: Text('CNIC pictures', style: GoogleFonts.dmSans(color: _mint, fontSize: 13, fontWeight: FontWeight.w800)),
                ),
                StaffCnicDocumentsPanel(studentId: int.parse('${widget.student['id'] ?? widget.student['student_id']}')),
                Divider(color: Colors.white.withOpacity(0.15), height: 22),
              ],
              _editField(
                controller: _nameCtrl,
                label: 'Resident full name',
                icon: Icons.person_outline,
                validator: _nameValidator,
                inputFormatters: _nameFormatters,
              ),

              const SizedBox(height: 10),

              _editField(
                controller: _emailCtrl,
                label: 'Resident personal email',
                icon: Icons.email_outlined,
                validator: _emailValidator,
                keyboardType: TextInputType.emailAddress,
                inputFormatters: [LengthLimitingTextInputFormatter(180)],
              ),

              const SizedBox(height: 10),

              _editField(
                controller: _phoneCtrl,
                label: 'Resident Phone',
                icon: Icons.phone_outlined,
                validator: _phoneValidator,
                keyboardType: TextInputType.phone,
                inputFormatters: _phoneFormatters,
              ),

              const SizedBox(height: 10),

              _editField(
                controller: _cnicCtrl,
                label: 'Resident CNIC',
                icon: Icons.badge_outlined,
                validator: _cnicValidator,
                keyboardType: TextInputType.number,
                inputFormatters: _cnicFormatters,
              ),

              const SizedBox(height: 10),

              _editField(
                controller: _addressCtrl,
                label: 'Resident address (optional)',
                icon: Icons.home_outlined,
                maxLines: 2,
                required: false,
                validator: _addressValidator,
                inputFormatters: [LengthLimitingTextInputFormatter(400)],
              ),

              const SizedBox(height: 10),
              _editField(controller: _cityCtrl, label: 'Resident city (optional)', icon: Icons.location_city_outlined, required: false, validator: _shortTextValidator, inputFormatters: _nameFormatters),
              const SizedBox(height: 10),
              _editField(controller: _instituteCtrl, label: 'Institute / university (optional)', icon: Icons.school_outlined, required: false, validator: _shortTextValidator, inputFormatters: [LengthLimitingTextInputFormatter(180)]),
              const SizedBox(height: 10),
              _editField(controller: _departmentCtrl, label: 'Department / program (optional)', icon: Icons.menu_book_outlined, required: false, validator: _shortTextValidator, inputFormatters: [LengthLimitingTextInputFormatter(180)]),
              // Round 19: admission and planned joining dates removed from this form.

              const SizedBox(height: 16),

              Align(
                alignment: Alignment.centerLeft,
                child: Text(
                  'Guardian Information',
                  style: GoogleFonts.dmSans(
                    color: _mint,
                    fontWeight: FontWeight.w700,
                    fontSize: 11,
                  ),
                ),
              ),

              const SizedBox(height: 10),

              _editField(
                controller: _parentCtrl,
                label: 'Guardian Name',
                icon: Icons.family_restroom_rounded,
                validator: _nameValidator,
                inputFormatters: _nameFormatters,
              ),

              const SizedBox(height: 10),

              _editField(
                controller: _relationshipCtrl,
                label: 'Relationship (e.g. Mother)',
                icon: Icons.family_restroom_rounded,
                validator: _shortTextValidator,
                inputFormatters: _nameFormatters,
              ),

              const SizedBox(height: 10),

              _editField(
                controller: _parentPhoneCtrl,
                label: 'Guardian Phone',
                icon: Icons.phone_outlined,
                validator: _phoneValidator,
                keyboardType: TextInputType.phone,
                inputFormatters: _phoneFormatters,
              ),

              const SizedBox(height: 10),

              _editField(
                controller: _parentEmailCtrl,
                label: 'Guardian personal email',
                icon: Icons.email_outlined,
                validator: _emailValidator,
                keyboardType: TextInputType.emailAddress,
                inputFormatters: [LengthLimitingTextInputFormatter(180)],
              ),

              const SizedBox(height: 10),

              _editField(
                controller: _parentAddressCtrl,
                label: 'Guardian address (optional)',
                icon: Icons.home_outlined,
                maxLines: 2,
                required: false,
                validator: _addressValidator,
                inputFormatters: [LengthLimitingTextInputFormatter(400)],
              ),

              const SizedBox(height: 10),
              _editField(controller: _parentCityCtrl, label: 'Guardian city (optional)', icon: Icons.location_city_outlined, required: false, validator: _shortTextValidator, inputFormatters: _nameFormatters),
              const SizedBox(height: 10),
              // Round 18: guardian CNIC is always required.
              _editField(controller: _parentCnicCtrl, label: 'Guardian CNIC', icon: Icons.badge_outlined, validator: _cnicValidator, keyboardType: TextInputType.number, inputFormatters: _cnicFormatters),

              // Round 18: "Residents & guardians" is merged in here: the
              // guardian logins of this student open from their record.
              if (!widget.isNew && int.tryParse('${widget.student['id']}') != null) ...[
                const SizedBox(height: 14),
                Center(
                  child: OutlinedButton.icon(
                    style: OutlinedButton.styleFrom(
                      foregroundColor: _mint,
                      side: BorderSide(color: _mint.withOpacity(.55)),
                      padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 12),
                    ),
                    onPressed: () => Navigator.push(
                      context,
                      MaterialPageRoute(
                        builder: (_) => GuardiansScreen(
                          studentId: int.parse('${widget.student['id']}'),
                          studentName: '${widget.student['name'] ?? ''}',
                        ),
                      ),
                    ),
                    icon: const Icon(Icons.family_restroom_rounded, size: 18),
                    label: const Text('Guardian accounts (logins)'),
                  ),
                ),
              ],

              const SizedBox(height: 16),

              // Round 19: smaller, centred save button.
              Center(child: SizedBox(width: 280, child: _PrimaryButton(
                text: _saving
                    ? 'Saving...'
                    : (widget.isNew ? 'Create Resident Record' : 'Save Changes'),
                icon: Icons.save_rounded,
                onPressed: _saving ? null : _save,
              ))),
            ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _editField({
    required TextEditingController controller,
    required String label,
    required IconData icon,
    int maxLines = 1,
    bool required = true,
    String? Function(String value)? validator,
    List<TextInputFormatter>? inputFormatters,
    TextInputType? keyboardType,
  }) {
    return TextFormField(
      controller: controller,
      maxLines: maxLines,
      keyboardType: keyboardType,
      inputFormatters: inputFormatters,
      autovalidateMode: AutovalidateMode.onUserInteraction,
      validator: (value) {
        final text = value?.trim() ?? '';
        if (text.isEmpty) return required ? 'This field is required.' : null;
        return validator?.call(text);
      },
      style: GoogleFonts.dmSans(color: Colors.white, fontSize: 11),
      decoration: _inputDecoration(label, icon: icon),
    );
  }

  static final List<TextInputFormatter> _nameFormatters = [
    FilteringTextInputFormatter.allow(RegExp(r"[A-Za-z .'-]")),
    LengthLimitingTextInputFormatter(160),
  ];
  static final List<TextInputFormatter> _phoneFormatters = [
    FilteringTextInputFormatter.digitsOnly,
    LengthLimitingTextInputFormatter(11),
  ];
  static final List<TextInputFormatter> _cnicFormatters = [
    FilteringTextInputFormatter.digitsOnly,
    LengthLimitingTextInputFormatter(13),
  ];
  static final List<TextInputFormatter> _dateFormatters = [
    FilteringTextInputFormatter.allow(RegExp(r'[0-9-]')),
    LengthLimitingTextInputFormatter(10),
  ];

  String? _nameValidator(String value) => RegExp(r"^[A-Za-z][A-Za-z .'-]{1,159}$").hasMatch(value)
      ? null : 'Use at least 2 letters; numbers and symbols are not allowed.';
  String? _shortTextValidator(String value) => value.length >= 2
      ? null : 'Enter at least 2 characters.';
  String? _emailValidator(String value) => RegExp(r'^[^\s@]+@[^\s@]+\.[^\s@]+$').hasMatch(value)
      ? null : 'Enter a valid email address.';
  String? _phoneValidator(String value) => RegExp(r'^03\d{9}$').hasMatch(value)
      ? null : 'Use 03XXXXXXXXX (11 digits).';
  String? _cnicValidator(String value) => RegExp(r'^\d{13}$').hasMatch(value)
      ? null : 'CNIC must contain exactly 13 digits.';
  String? _addressValidator(String value) => value.length >= 5
      ? null : 'Enter at least 5 characters.';
  String? _dateValidator(String value) {
    final validShape = RegExp(r'^\d{4}-\d{2}-\d{2}$').hasMatch(value);
    return validShape && DateTime.tryParse(value) != null
        ? null : 'Use a real date in YYYY-MM-DD format.';
  }
}

// =============================================================================
// 7. FEES & RENT
// =============================================================================

class WardenFeesScreen extends StatefulWidget {
  final String hostelName;

  const WardenFeesScreen({super.key, required this.hostelName});

  @override
  State<WardenFeesScreen> createState() => _WardenFeesScreenState();
}

class _WardenFeesScreenState extends State<WardenFeesScreen> {
  final _searchController = TextEditingController();
  List<Map<String, dynamic>> _records = [];
  List<Map<String, dynamic>> _registeredRooms = [];
  bool _loading = true;
  String? _loadError;
  String _filter = 'All';
  String? _selectedFloor;
  String? _selectedRoom;
  DateTime _selectedMonth = DateTime.now();

  String get _billingMonth {
    return '${_selectedMonth.year.toString().padLeft(4, '0')}-${_selectedMonth.month.toString().padLeft(2, '0')}-01';
  }

  String get _monthLabel {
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
    return '${months[_selectedMonth.month - 1]} ${_selectedMonth.year}';
  }

  String _isoDate(DateTime value) =>
      '${value.year.toString().padLeft(4, '0')}-${value.month.toString().padLeft(2, '0')}-${value.day.toString().padLeft(2, '0')}';

  String _billingMonthLabel(dynamic value) {
    final date = DateTime.tryParse(value?.toString().split('T').first ?? '');
    if (date == null) return 'Unknown month';
    const months = [
      'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec',
    ];
    return '${months[date.month - 1]} ${date.year}';
  }

  Future<void> _pickMonth() async {
    DateTime draft = _selectedMonth;
    final picked = await showDialog<DateTime>(
      context: context,
      useRootNavigator: false,
      builder: (dialogContext) => StatefulBuilder(
        builder: (dialogContext, setDialogState) => Dialog(
          insetPadding: const EdgeInsets.symmetric(
            horizontal: 24,
            vertical: 24,
          ),
          backgroundColor: const Color(0xFFF2F5F5),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(24),
          ),
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 340),
            child: Padding(
              padding: const EdgeInsets.fromLTRB(12, 18, 12, 10),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  const Align(
                    alignment: Alignment.centerLeft,
                    child: Padding(
                      padding: EdgeInsets.symmetric(horizontal: 10),
                      child: Text('Select rent month', style: TextStyle(color: Color(0xFF06383A), fontWeight: FontWeight.w800, fontSize: 16)),
                    ),
                  ),
                  // Round 18: dark text on the light dialog so every date is readable.
                  Theme(
                    data: Theme.of(context).copyWith(
                      colorScheme: const ColorScheme.light(
                        primary: Color(0xFF0A6B6E),
                        onPrimary: Colors.white,
                        surface: Color(0xFFF2F5F5),
                        onSurface: Colors.black87,
                      ),
                      textTheme: Theme.of(context).textTheme.apply(bodyColor: Colors.black87, displayColor: Colors.black87),
                      // The app's dark date-picker theme uses white text; override it here.
                      datePickerTheme: DatePickerThemeData(
                        weekdayStyle: const TextStyle(color: Colors.black54, fontWeight: FontWeight.w600),
                        subHeaderForegroundColor: Colors.black87,
                        dayForegroundColor: WidgetStateProperty.resolveWith((st) => st.contains(WidgetState.selected) ? Colors.white : (st.contains(WidgetState.disabled) ? Colors.black26 : Colors.black87)),
                        dayBackgroundColor: WidgetStateProperty.resolveWith((st) => st.contains(WidgetState.selected) ? const Color(0xFF0A6B6E) : Colors.transparent),
                        todayForegroundColor: WidgetStateProperty.resolveWith((st) => st.contains(WidgetState.selected) ? Colors.white : const Color(0xFF0A6B6E)),
                        todayBackgroundColor: WidgetStateProperty.resolveWith((st) => st.contains(WidgetState.selected) ? const Color(0xFF0A6B6E) : Colors.transparent),
                        todayBorder: const BorderSide(color: Color(0xFF0A6B6E)),
                        yearForegroundColor: WidgetStateProperty.resolveWith((st) => st.contains(WidgetState.selected) ? Colors.white : Colors.black87),
                        yearBackgroundColor: WidgetStateProperty.resolveWith((st) => st.contains(WidgetState.selected) ? const Color(0xFF0A6B6E) : Colors.transparent),
                      ),
                    ),
                    child: CalendarDatePicker(
                      initialDate: draft,
                      firstDate: DateTime(2020),
                      lastDate: DateTime(DateTime.now().year + 10),
                      onDateChanged: (value) =>
                          setDialogState(() => draft = value),
                    ),
                  ),
                  Row(
                    mainAxisAlignment: MainAxisAlignment.end,
                    children: [
                      TextButton(
                        onPressed: () => Navigator.pop(dialogContext),
                        child: const Text('Cancel'),
                      ),
                      TextButton(
                        onPressed: () => Navigator.pop(dialogContext, draft),
                        child: const Text('Done'),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
    if (picked == null) return;
    setState(() => _selectedMonth = DateTime(picked.year, picked.month));
    await _loadRecords();
  }

  Future<void> _changeMonth(int offset) async {
    setState(() {
      _selectedMonth = DateTime(
        _selectedMonth.year,
        _selectedMonth.month + offset,
      );
    });
    await _loadRecords();
  }

  @override
  void initState() {
    super.initState();
    _loadRecords();
    _loadRegisteredRooms();
  }

  @override
  void dispose() {
    _searchController.dispose();
    super.dispose();
  }

  Future<void> _loadRecords() async {
    if (mounted)
      setState(() {
        _loading = true;
        _loadError = null;
      });
    try {
      final rows = await Api().getWardenFeeRecords(_billingMonth);
      if (!mounted) return;
      setState(() {
        _records = rows
            .whereType<Map>()
            .map((row) => Map<String, dynamic>.from(row))
            .toList();
        _loading = false;
        _loadError = null;
      });
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _loading = false;
        _loadError = error.toString().replaceFirst('Exception: ', '');
      });
      _mobileToast(
        context,
        error.toString().replaceFirst('Exception: ', ''),
        error: true,
      );
    }
  }

  Future<void> _loadRegisteredRooms() async {
    try {
      final rows = await Api().getWardenRooms();
      if (!mounted) return;
      setState(() {
        _registeredRooms = rows
            .whereType<Map>()
            .map((row) => Map<String, dynamic>.from(row))
            .toList();
      });
    } catch (_) {
      // Rent records remain usable even if the optional location filter fails.
    }
  }

  double _amount(dynamic value) => double.tryParse('${value ?? 0}') ?? 0;

  String _money(dynamic value) => formatPkr(value);

  String _floorLabel(String floor) {
    return floor.toLowerCase().contains('floor') ? floor : 'Floor $floor';
  }

  List<Map<String, dynamic>> get _locationSource =>
      _registeredRooms.isNotEmpty ? _registeredRooms : _records;

  List<String> get _floors {
    final values = _locationSource
        .map((record) => '${record['floor_label'] ?? ''}'.trim())
        .where((value) => value.isNotEmpty && value != 'null')
        .toSet()
        .toList();
    values.sort();
    return values;
  }

  List<String> get _rooms {
    final values = _locationSource
        .where((record) =>
            _selectedFloor == null ||
            '${record['floor_label'] ?? ''}'.trim() == _selectedFloor)
        .map((record) => '${record['room_number'] ?? ''}'.trim())
        .where((value) => value.isNotEmpty && value != 'null')
        .toSet()
        .toList();
    values.sort();
    return values;
  }

  List<Map<String, dynamic>> get _visibleRecords {
    final search = _searchController.text.trim().toLowerCase();
    return _records.where((record) {
      final due = _amount(record['remaining_amount']);
      final paid = record['invoice_id'] != null && due <= 0;
      final matchesFilter =
          _filter == 'All' ||
          (_filter == 'Paid' && paid) ||
          (_filter == 'Due' && !paid);
      final name = record['student_name']?.toString().toLowerCase() ?? '';
      final matchesFloor =
          _selectedFloor == null ||
          '${record['floor_label'] ?? ''}'.trim() == _selectedFloor;
      final matchesRoom =
          _selectedRoom == null ||
          '${record['room_number'] ?? ''}'.trim() == _selectedRoom;
      return matchesFilter &&
          matchesFloor &&
          matchesRoom &&
          (search.isEmpty || name.contains(search));
    }).toList();
  }

  Future<void> _showCashForm(Map<String, dynamic> record) async {
    final invoiceId = int.tryParse('${record['invoice_id']}');
    if (invoiceId == null) {
      _mobileToast(
        context,
        'A rent invoice must be set up before recording cash.',
        error: true,
      );
      return;
    }
    final existingPaymentId = int.tryParse(
      '${record['latest_cash_payment_id']}',
    );
    final amountController = TextEditingController(
      text: _amount(
        existingPaymentId == null
            ? record['remaining_amount']
            : record['latest_cash_amount'],
      ).toStringAsFixed(0),
    );
    final noteController = TextEditingController(
      text: record['latest_cash_note']?.toString() ?? '',
    );
    final today = DateTime.now();
    final receivedOn =
        '${today.year.toString().padLeft(4, '0')}-${today.month.toString().padLeft(2, '0')}-${today.day.toString().padLeft(2, '0')}';
    final submitted = await showDialog<bool>(
      context: context,
      builder: (dialogContext) => AlertDialog(
        backgroundColor: const Color(0xFF07393C),
        title: Text(
          existingPaymentId == null ? 'Record cash rent' : 'Edit cash rent',
          style: GoogleFonts.dmSans(
            color: Colors.white,
            fontWeight: FontWeight.w800,
          ),
        ),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              '${record['student_name']} · ${_money(record['remaining_amount'])} remaining',
              style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 10),
            ),
            const SizedBox(height: 12),
            TextField(
              controller: amountController,
              keyboardType: const TextInputType.numberWithOptions(
                decimal: true,
              ),
              style: const TextStyle(color: Colors.white),
              decoration: _inputDecoration(
                'Cash amount (PKR)',
                icon: Icons.payments_outlined,
              ),
            ),
            const SizedBox(height: 10),
            TextField(
              controller: noteController,
              maxLines: 2,
              style: const TextStyle(color: Colors.white),
              decoration: _inputDecoration(
                'Note / receipt book reference',
                icon: Icons.note_outlined,
              ),
            ),
          ],
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(dialogContext),
            child: const Text('Cancel'),
          ),
          ElevatedButton(
            onPressed: () async {
              final amount = double.tryParse(amountController.text.trim());
              if (amount == null || amount <= 0) {
                _mobileToast(
                  context,
                  'Enter a valid cash amount.',
                  error: true,
                );
                return;
              }
              try {
                if (existingPaymentId == null) {
                  await Api().recordWardenCashFeePayment(
                    invoiceId: invoiceId,
                    amount: amount,
                    receivedOn: receivedOn,
                    note: noteController.text,
                  );
                } else {
                  await Api().updateWardenCashFeePayment(
                    paymentId: existingPaymentId,
                    amount: amount,
                    receivedOn:
                        record['latest_cash_received_on']
                            ?.toString()
                            .split('T')
                            .first ??
                        receivedOn,
                    note: noteController.text,
                  );
                }
                if (dialogContext.mounted) Navigator.pop(dialogContext, true);
              } catch (error) {
                if (mounted)
                  _mobileToast(
                    context,
                    error.toString().replaceFirst('Exception: ', ''),
                    error: true,
                  );
              }
            },
            style: ElevatedButton.styleFrom(
              backgroundColor: _teal,
              foregroundColor: Colors.white,
            ),
            child: Text(
              existingPaymentId == null ? 'Mark received' : 'Save payment',
            ),
          ),
        ],
      ),
    );
    amountController.dispose();
    noteController.dispose();
    if (submitted == true) {
      await _loadRecords();
      if (mounted) _mobileToast(context, 'Cash rent record saved.');
    }
  }

  Future<void> _setupRentRecord(Map<String, dynamic> record) async {
    final bookingId = int.tryParse('${record['booking_id']}');
    if (bookingId == null) {
      _mobileToast(context, 'Resident allocation was not found.', error: true);
      return;
    }
    try {
      await Api().setupWardenRentRecord(
        bookingId: bookingId,
        billingMonth: _billingMonth,
      );
      await _loadRecords();
      if (mounted) {
        _mobileToast(
          context,
          'Monthly rent record is ready. You can now mark cash received.',
        );
      }
    } catch (error) {
      if (mounted) {
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
      }
    }
  }

  Future<void> _viewReceipt(Map<String, dynamic> record) async {
    final receiptId = int.tryParse('${record['receipt_id']}');
    if (receiptId == null) return;
    try {
      final response = await Api().downloadFeeReceipt(receiptId);
      final type =
          response.headers['content-type'] ??
          record['receipt_content_type']?.toString() ??
          '';
      if (!mounted) return;
      if (type.startsWith('image/')) {
        await showDialog<void>(
          context: context,
          builder: (_) => Dialog(
            child: InteractiveViewer(child: Image.memory(response.bodyBytes)),
          ),
        );
      } else {
        await showDialog<void>(
          context: context,
          builder: (_) => Dialog(
            child: SizedBox(
              width: 700,
              height: 700,
              child: PdfPreview(build: (_) async => response.bodyBytes),
            ),
          ),
        );
      }
    } catch (error) {
      if (mounted)
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
    }
  }

  Future<void> _verifyReceipt(Map<String, dynamic> record) async {
    final receiptId = int.tryParse('${record['receipt_id']}');
    if (receiptId == null) return;
    await _viewReceipt(record);
    if (!mounted) return;
    var paymentMethod = 'Online';
    var paymentDate = DateTime.now();
    try {
      final approval = await showDialog<(String, DateTime)?>(
        context: context,
        builder: (dialogContext) => StatefulBuilder(builder: (context, setLocal) => AlertDialog(
          backgroundColor: const Color(0xFF07393C),
          title: Text('Confirm rent payment', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800)),
          content: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text('${_billingMonthLabel(record['billing_month'])} · ${_money(record['receipt_amount'])}', style: GoogleFonts.dmSans(color: Colors.white70)),
            const SizedBox(height: 12),
            const Text('Review the uploaded evidence. Record the payment method and the date the resident actually paid.', style: TextStyle(color: Colors.white70)),
            const SizedBox(height: 12),
            DropdownButtonFormField<String>(value: paymentMethod, decoration: _inputDecoration('Payment method', icon: Icons.payments_outlined), items: const [DropdownMenuItem(value: 'Online', child: Text('Online transfer')), DropdownMenuItem(value: 'Cash', child: Text('Cash'))], onChanged: (value) { if (value != null) setLocal(() => paymentMethod = value); }),
            const SizedBox(height: 10),
            OutlinedButton.icon(onPressed: () async { final picked = await showDatePicker(context: dialogContext, initialDate: paymentDate, firstDate: DateTime(2000), lastDate: DateTime.now()); if (picked != null) setLocal(() => paymentDate = picked); }, icon: const Icon(Icons.event_outlined), label: Text('Paid on ${_isoDate(paymentDate)}')),
          ]),
          actions: [TextButton(onPressed: () => Navigator.pop(dialogContext), child: const Text('Cancel')), FilledButton(onPressed: () => Navigator.pop(dialogContext, (paymentMethod, paymentDate)), child: const Text('Confirm payment'))],
        )),
      );
      if (approval == null) return;
      await Api().reviewWardenFeeReceipt(
        receiptId: receiptId,
        status: 'verified',
        note: 'Verified by warden after receipt review.',
        paymentMethod: approval.$1,
        paidAt: approval.$2,
      );
      await _loadRecords();
      if (mounted)
        _mobileToast(context, 'Receipt verified and rent balance updated.');
    } catch (error) {
      if (mounted)
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
    }
  }

  @override
  Widget build(BuildContext context) {
    final paid = _records
        .where(
          (record) =>
              record['invoice_id'] != null &&
              _amount(record['remaining_amount']) <= 0,
        )
        .length;
    final outstanding = _records.fold<double>(
      0,
      (total, record) => total + _amount(record['remaining_amount']),
    );
    return _WardenPage(
      title: 'Rent',
      hostelName: widget.hostelName,
      child: RefreshIndicator(
        onRefresh: _loadRecords,
        child: ListView(
          physics: const AlwaysScrollableScrollPhysics(
            parent: BouncingScrollPhysics(),
          ),
          padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
          children: [
            _GlassCard(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Rent',
                    style: GoogleFonts.dmSans(
                      color: Colors.white,
                      fontWeight: FontWeight.w800,
                      fontSize: 13,
                    ),
                  ),
                  const SizedBox(height: 8),
                  // 17.x: the month switcher gets its own full-width bar so
                  // it no longer runs into the Outstanding figure below.
                  Container(
                    decoration: BoxDecoration(
                      color: Colors.white.withOpacity(0.06),
                      borderRadius: BorderRadius.circular(12),
                      border: Border.all(color: _mint.withOpacity(0.25)),
                    ),
                    child: Row(
                      children: [
                        IconButton(
                          tooltip: 'Previous month',
                          onPressed: () => _changeMonth(-1),
                          icon: const Icon(Icons.chevron_left_rounded),
                          color: _mint,
                          visualDensity: VisualDensity.compact,
                        ),
                        Expanded(
                          child: InkWell(
                            onTap: _pickMonth,
                            borderRadius: BorderRadius.circular(10),
                            child: Padding(
                              padding: const EdgeInsets.symmetric(vertical: 8),
                              child: Row(
                                mainAxisAlignment: MainAxisAlignment.center,
                                children: [
                                  Icon(Icons.calendar_month_outlined, size: 16, color: _mint),
                                  const SizedBox(width: 6),
                                  Flexible(
                                    child: Text(
                                      _monthLabel,
                                      maxLines: 1,
                                      overflow: TextOverflow.ellipsis,
                                      style: GoogleFonts.dmSans(
                                        color: _mint,
                                        fontWeight: FontWeight.w700,
                                        fontSize: 12,
                                      ),
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          ),
                        ),
                        IconButton(
                          tooltip: 'Next month',
                          onPressed: () => _changeMonth(1),
                          icon: const Icon(Icons.chevron_right_rounded),
                          color: _mint,
                          visualDensity: VisualDensity.compact,
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 12),
                  Row(
                    children: [
                      _metric('${_records.length}', 'Residents'),
                      _metric('$paid', 'Paid'),
                      _metric(_money(outstanding), 'Outstanding'),
                    ],
                  ),
                ],
              ),
            ),
            const SizedBox(height: 12),
            TextField(
              controller: _searchController,
              onChanged: (_) => setState(() {}),
              style: const TextStyle(color: Colors.white),
              decoration: _inputDecoration(
                'Search registered resident',
                icon: Icons.search_rounded,
              ),
            ),
            const SizedBox(height: 10),
            Row(
              children: [
                Expanded(
                  child: DropdownButtonFormField<String>(
                    value: _selectedFloor,
                    isExpanded: true,
                    dropdownColor: const Color(0xFF07393C),
                    iconEnabledColor: _mint,
                    style: GoogleFonts.dmSans(color: Colors.white, fontSize: 11),
                    decoration: _inputDecoration(
                      'All floors',
                      icon: Icons.layers_outlined,
                    ),
                    items: [
                      DropdownMenuItem<String>(
                        value: null,
                        child: Text('All floors', style: GoogleFonts.dmSans(color: Colors.white)),
                      ),
                      ..._floors.map(
                        (floor) => DropdownMenuItem<String>(
                          value: floor,
                          child: Text(
                            _floorLabel(floor),
                            overflow: TextOverflow.ellipsis,
                            style: GoogleFonts.dmSans(color: Colors.white),
                          ),
                        ),
                      ),
                    ],
                    onChanged: (floor) => setState(() {
                      _selectedFloor = floor;
                      if (_selectedRoom != null && !_rooms.contains(_selectedRoom)) {
                        _selectedRoom = null;
                      }
                    }),
                  ),
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: DropdownButtonFormField<String>(
                    value: _selectedRoom,
                    isExpanded: true,
                    dropdownColor: const Color(0xFF07393C),
                    iconEnabledColor: _mint,
                    style: GoogleFonts.dmSans(color: Colors.white, fontSize: 11),
                    decoration: _inputDecoration(
                      'All rooms',
                      icon: Icons.meeting_room_outlined,
                    ),
                    items: [
                      DropdownMenuItem<String>(
                        value: null,
                        child: Text('All rooms', style: GoogleFonts.dmSans(color: Colors.white)),
                      ),
                      ..._rooms.map(
                        (room) => DropdownMenuItem<String>(
                          value: room,
                          child: Text(
                            'Room $room',
                            overflow: TextOverflow.ellipsis,
                            style: GoogleFonts.dmSans(color: Colors.white),
                          ),
                        ),
                      ),
                    ],
                    onChanged: (room) => setState(() => _selectedRoom = room),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 10),
            Row(
              children: ['All', 'Paid', 'Due']
                  .map(
                    (filter) => Expanded(
                      child: Padding(
                        padding: EdgeInsets.only(
                          right: filter == 'Due' ? 0 : 7,
                        ),
                        child: _filterButton(filter),
                      ),
                    ),
                  )
                  .toList(),
            ),
            const SizedBox(height: 12),
            if (_loading)
              const Padding(
                padding: EdgeInsets.all(32),
                child: Center(child: CircularProgressIndicator()),
              )
            else if (_loadError != null)
              Padding(
                padding: const EdgeInsets.all(28),
                child: Column(
                  children: [
                    Text(
                      'Rent records could not load.',
                      style: GoogleFonts.dmSans(
                        color: Colors.white,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                    const SizedBox(height: 6),
                    Text(
                      'Apply the latest database migration, restart the backend, then try again.',
                      textAlign: TextAlign.center,
                      style: GoogleFonts.dmSans(
                        color: Colors.white60,
                        fontSize: 10,
                      ),
                    ),
                    TextButton(
                      onPressed: _loadRecords,
                      child: const Text('Retry'),
                    ),
                  ],
                ),
              )
            else if (_visibleRecords.isEmpty)
              Padding(
                padding: const EdgeInsets.all(28),
                child: Center(
                  child: Text(
                    'No registered resident rent records found.',
                    style: GoogleFonts.dmSans(color: Colors.white70),
                  ),
                ),
              )
            else
              ..._visibleRecords.map(_recordCard),
          ],
        ),
      ),
    );
  }

  Widget _metric(String value, String label) => Expanded(
    child: Column(
      children: [
        FittedBox(
          fit: BoxFit.scaleDown,
          child: Text(
            value,
            maxLines: 1,
            style: GoogleFonts.dmSans(
              color: _mint,
              fontWeight: FontWeight.w800,
              fontSize: 12,
            ),
          ),
        ),
        const SizedBox(height: 2),
        Text(
          label,
          style: GoogleFonts.dmSans(color: Colors.white60, fontSize: 8),
        ),
      ],
    ),
  );

  Widget _filterButton(String filter) {
    final selected = _filter == filter;
    return InkWell(
      onTap: () => setState(() => _filter = filter),
      borderRadius: BorderRadius.circular(12),
      child: Container(
        height: 36,
        decoration: BoxDecoration(
          color: selected
              ? _teal.withOpacity(0.28)
              : Colors.black.withOpacity(0.2),
          borderRadius: BorderRadius.circular(12),
          border: Border.all(
            color: selected
                ? _mint.withOpacity(0.5)
                : Colors.white.withOpacity(0.08),
          ),
        ),
        child: Center(
          child: Text(
            filter,
            style: GoogleFonts.dmSans(
              color: selected ? _mint : Colors.white70,
              fontSize: 9,
              fontWeight: FontWeight.w700,
            ),
          ),
        ),
      ),
    );
  }

  Widget _recordCard(Map<String, dynamic> record) {
    final hasInvoice = record['invoice_id'] != null;
    final remaining = _amount(record['remaining_amount']);
    final paid = hasInvoice && remaining <= 0;
    final paidLate = paid && (record['paid_late'] == true || record['paid_late']?.toString().toLowerCase() == 'true');
    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: InkWell(
        onTap: () async {
          final studentId = int.tryParse('${record['student_id']}');
          if (studentId == null) return;
          await Navigator.push(
            context,
            MaterialPageRoute(
              builder: (_) => WardenStudentRentDetailScreen(
                hostelName: widget.hostelName,
                studentId: studentId,
                studentName: record['student_name']?.toString() ?? 'Resident',
                bookingId: int.tryParse('${record['booking_id']}'),
                floor: record['floor_label'],
                room: record['room_number'],
                bed: record['bed_number'],
              ),
            ),
          );
          if (mounted) await _loadRecords();
        },
        borderRadius: BorderRadius.circular(20),
        child: _GlassCard(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  CircleAvatar(
                    radius: 21,
                    backgroundColor: _teal.withOpacity(0.2),
                    child: Text(
                      (record['student_name']?.toString().isNotEmpty ?? false)
                          ? record['student_name'].toString()[0].toUpperCase()
                          : 'S',
                      style: GoogleFonts.dmSans(
                        color: _mint,
                        fontWeight: FontWeight.w800,
                      ),
                    ),
                  ),
                  const SizedBox(width: 11),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          record['student_name']?.toString() ?? 'Resident',
                          style: GoogleFonts.dmSans(
                            color: Colors.white,
                            fontWeight: FontWeight.w800,
                          ),
                        ),
                        const SizedBox(height: 3),
                        Text(
                          _allocationDetail(
                            floor: record['floor_label'],
                            room: record['room_number'],
                            bed: record['bed_number'],
                          ),
                          style: GoogleFonts.dmSans(
                            color: Colors.white60,
                            fontSize: 9,
                          ),
                        ),
                      ],
                    ),
                  ),
                  Column(
                    children: [
                      _feeStatusChip(
                        !hasInvoice
                            ? 'Setup needed'
                            : paid
                            ? (paidLate ? 'Paid late' : 'Paid')
                            : 'Due',
                      ),
                      const SizedBox(height: 5),
                      const Icon(
                        Icons.chevron_right_rounded,
                        color: Colors.white70,
                      ),
                    ],
                  ),
                ],
              ),
              const SizedBox(height: 12),
              Row(
                children: [
                  Expanded(
                    child: _amountLabel(
                      'Monthly rent',
                      _money(
                        hasInvoice
                            ? record['invoice_amount']
                            : record['room_monthly_rent'],
                      ),
                    ),
                  ),
                  Expanded(
                    child: _amountLabel('Paid', _money(record['paid_amount'])),
                  ),
                  Expanded(child: _amountLabel('Balance', _money(remaining))),
                ],
              ),
              const SizedBox(height: 9),
              Text(
                'Tap to view full rent history and payment details.',
                style: GoogleFonts.dmSans(color: _mint, fontSize: 9),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _amountLabel(String label, String amount) => Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      Text(
        label,
        style: GoogleFonts.dmSans(color: Colors.white60, fontSize: 8),
      ),
      const SizedBox(height: 2),
      Text(
        amount,
        style: GoogleFonts.dmSans(
          color: Colors.white,
          fontWeight: FontWeight.w700,
          fontSize: 9,
        ),
      ),
    ],
  );

  Widget _feeStatusChip(String text) {
    final isPaid = text == 'Paid';
    final isLatePaid = text == 'Paid late';
    final isSetup = text == 'Setup needed';
    final color = isLatePaid
        ? _orange
        : isPaid
        ? _mint
        : isSetup
        ? Colors.white54
        : _orange;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
      decoration: BoxDecoration(
        color: color.withOpacity(0.14),
        borderRadius: BorderRadius.circular(20),
      ),
      child: Text(
        text,
        style: GoogleFonts.dmSans(
          color: color,
          fontSize: 8,
          fontWeight: FontWeight.w800,
        ),
      ),
    );
  }
}

// =============================================================================
// 8. EMPTY BEDS
// =============================================================================

class WardenStudentRentDetailScreen extends StatefulWidget {
  final String hostelName;
  final int studentId;
  final String studentName;
  final int? bookingId;
  final dynamic floor;
  final dynamic room;
  final dynamic bed;

  const WardenStudentRentDetailScreen({
    super.key,
    required this.hostelName,
    required this.studentId,
    required this.studentName,
    required this.bookingId,
    required this.floor,
    required this.room,
    required this.bed,
  });

  @override
  State<WardenStudentRentDetailScreen> createState() =>
      _WardenStudentRentDetailScreenState();
}

class _WardenStudentRentDetailScreenState
    extends State<WardenStudentRentDetailScreen> {
  List<Map<String, dynamic>> _records = [];
  bool _loading = true;
  String? _error;

  @override
  void initState() {
    super.initState();
    _load();
  }

  double _amount(dynamic value) => double.tryParse('${value ?? 0}') ?? 0;
  String _money(dynamic value) => formatPkr(value);
  String _isoDate(DateTime value) =>
      '${value.year.toString().padLeft(4, '0')}-${value.month.toString().padLeft(2, '0')}-${value.day.toString().padLeft(2, '0')}';

  String _monthLabel(dynamic value) {
    final date = DateTime.tryParse(value?.toString().split('T').first ?? '');
    if (date == null) return 'Unknown month';
    const months = [
      'Jan',
      'Feb',
      'Mar',
      'Apr',
      'May',
      'Jun',
      'Jul',
      'Aug',
      'Sep',
      'Oct',
      'Nov',
      'Dec',
    ];
    return '${months[date.month - 1]} ${date.year}';
  }

  String get _currentMonth {
    final now = DateTime.now();
    return '${now.year.toString().padLeft(4, '0')}-${now.month.toString().padLeft(2, '0')}-01';
  }

  Future<void> _load() async {
    if (mounted)
      setState(() {
        _loading = true;
        _error = null;
      });
    try {
      final data = await Api().getWardenStudentRentRecords(widget.studentId);
      if (!mounted) return;
      setState(() {
        _records = List<dynamic>.from(data['records'] as List? ?? const [])
            .whereType<Map>()
            .map((row) => Map<String, dynamic>.from(row))
            .toList();
        _loading = false;
      });
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _loading = false;
        _error = error.toString().replaceFirst('Exception: ', '');
      });
    }
  }

  Future<void> _setUpCurrentMonth() async {
    if (widget.bookingId == null) {
      _mobileToast(
        context,
        'Assign a room before creating this rent record.',
        error: true,
      );
      return;
    }
    try {
      await Api().setupWardenRentRecord(
        bookingId: widget.bookingId!,
        billingMonth: _currentMonth,
      );
      await _load();
      if (mounted) _mobileToast(context, 'Current-month rent record created.');
    } catch (error) {
      if (mounted)
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
    }
  }

  Future<void> _recordCash(Map<String, dynamic> record) async {
    final invoiceId = int.tryParse('${record['invoice_id']}');
    if (invoiceId == null) return;
    final existingId = int.tryParse('${record['latest_cash_payment_id']}');
    final amountController = TextEditingController(
      text: _amount(
        existingId == null
            ? record['remaining_amount']
            : record['latest_cash_amount'],
      ).toStringAsFixed(0),
    );
    final noteController = TextEditingController(
      text: record['latest_cash_note']?.toString() ?? '',
    );
    var receivedOn =
        DateTime.tryParse(
          record['latest_cash_received_on']?.toString().split('T').first ?? '',
        ) ??
        DateTime.now();
    final saved = await showDialog<bool>(
      context: context,
      builder: (dialogContext) => StatefulBuilder(
        builder: (_, setDialogState) => AlertDialog(
          backgroundColor: const Color(0xFF07393C),
          title: Text(
            existingId == null ? 'Mark cash rent paid' : 'Edit cash payment',
            style: GoogleFonts.dmSans(
              color: Colors.white,
              fontWeight: FontWeight.w800,
            ),
          ),
          content: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                '${_monthLabel(record['billing_month'])} · ${_money(record['remaining_amount'])} remaining',
                style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 10),
              ),
              const SizedBox(height: 12),
              TextField(
                controller: amountController,
                keyboardType: const TextInputType.numberWithOptions(
                  decimal: true,
                ),
                style: const TextStyle(color: Colors.white),
                decoration: _inputDecoration(
                  'Cash amount (PKR)',
                  icon: Icons.payments_outlined,
                ),
              ),
              const SizedBox(height: 10),
              OutlinedButton.icon(
                onPressed: () async {
                  final picked = await showDatePicker(
                    context: dialogContext,
                    initialDate: receivedOn,
                    firstDate: DateTime(2020),
                    lastDate: DateTime(DateTime.now().year + 1),
                  );
                  if (picked != null) setDialogState(() => receivedOn = picked);
                },
                icon: const Icon(Icons.event_outlined, size: 17),
                label: Text('Received on: ${_isoDate(receivedOn)}'),
                style: OutlinedButton.styleFrom(
                  foregroundColor: _mint,
                  side: BorderSide(color: _mint.withOpacity(0.55)),
                ),
              ),
              const SizedBox(height: 10),
              TextField(
                controller: noteController,
                maxLines: 2,
                style: const TextStyle(color: Colors.white),
                decoration: _inputDecoration(
                  'Note / receipt book reference',
                  icon: Icons.note_outlined,
                ),
              ),
            ],
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(dialogContext),
              child: const Text('Cancel'),
            ),
            ElevatedButton(
              onPressed: () async {
                final amount = double.tryParse(amountController.text.trim());
                if (amount == null || amount <= 0) {
                  _mobileToast(
                    context,
                    'Enter a valid cash amount.',
                    error: true,
                  );
                  return;
                }
                try {
                  if (existingId == null) {
                    await Api().recordWardenCashFeePayment(
                      invoiceId: invoiceId,
                      amount: amount,
                      receivedOn: _isoDate(receivedOn),
                      note: noteController.text,
                    );
                  } else {
                    await Api().updateWardenCashFeePayment(
                      paymentId: existingId,
                      amount: amount,
                      receivedOn: _isoDate(receivedOn),
                      note: noteController.text,
                    );
                  }
                  if (dialogContext.mounted) Navigator.pop(dialogContext, true);
                } catch (error) {
                  if (mounted)
                    _mobileToast(
                      context,
                      error.toString().replaceFirst('Exception: ', ''),
                      error: true,
                    );
                }
              },
              style: ElevatedButton.styleFrom(
                backgroundColor: _teal,
                foregroundColor: Colors.white,
                minimumSize: const Size(112, 48),
                padding: const EdgeInsets.symmetric(
                  horizontal: 16,
                  vertical: 12,
                ),
              ),
              child: Text(
                existingId == null ? 'Mark paid' : 'Save payment',
                style: GoogleFonts.dmSans(
                  fontSize: 11,
                  fontWeight: FontWeight.w700,
                ),
              ),
            ),
          ],
        ),
      ),
    );
    amountController.dispose();
    noteController.dispose();
    if (saved == true) {
      await _load();
      if (mounted) _mobileToast(context, 'Cash payment saved.');
    }
  }

  Future<void> _viewReceipt(Map<String, dynamic> record) async {
    final receiptId = int.tryParse('${record['receipt_id']}');
    if (receiptId == null) return;
    try {
      final response = await Api().downloadFeeReceipt(receiptId);
      if (!mounted) return;
      final isImage = (response.headers['content-type'] ?? '').startsWith(
        'image/',
      );
      await showDialog<void>(
        context: context,
        builder: (_) => Dialog(
          child: isImage
              ? InteractiveViewer(child: Image.memory(response.bodyBytes))
              : SizedBox(
                  width: 700,
                  height: 700,
                  child: PdfPreview(build: (_) async => response.bodyBytes),
                ),
        ),
      );
    } catch (error) {
      if (mounted)
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
    }
  }

  Future<void> _verifyReceipt(Map<String, dynamic> record) async {
    final receiptId = int.tryParse('${record['receipt_id']}');
    if (receiptId == null) return;
    await _viewReceipt(record);
    if (!mounted) return;
    var paymentMethod = 'Online';
    var paymentDate = DateTime.now();
    try {
      final approval = await showDialog<(String, DateTime)?>(
        context: context,
        builder: (dialogContext) => StatefulBuilder(builder: (context, setLocal) => AlertDialog(
          backgroundColor: const Color(0xFF07393C),
          title: Text('Confirm rent payment', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800)),
          content: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text('${_monthLabel(record['billing_month'])} · ${_money(record['receipt_amount'])}', style: GoogleFonts.dmSans(color: Colors.white70)),
            const SizedBox(height: 12),
            const Text('Record the payment method and the date the resident actually paid.', style: TextStyle(color: Colors.white70)),
            const SizedBox(height: 12),
            DropdownButtonFormField<String>(value: paymentMethod, decoration: _inputDecoration('Payment method', icon: Icons.payments_outlined), items: const [DropdownMenuItem(value: 'Online', child: Text('Online transfer')), DropdownMenuItem(value: 'Cash', child: Text('Cash'))], onChanged: (value) { if (value != null) setLocal(() => paymentMethod = value); }),
            const SizedBox(height: 10),
            OutlinedButton.icon(onPressed: () async { final picked = await showDatePicker(context: dialogContext, initialDate: paymentDate, firstDate: DateTime(2000), lastDate: DateTime.now()); if (picked != null) setLocal(() => paymentDate = picked); }, icon: const Icon(Icons.event_outlined), label: Text('Paid on ${_isoDate(paymentDate)}')),
          ]),
          actions: [TextButton(onPressed: () => Navigator.pop(dialogContext), child: const Text('Cancel')), FilledButton(onPressed: () => Navigator.pop(dialogContext, (paymentMethod, paymentDate)), child: const Text('Confirm payment'))],
        )),
      );
      if (approval == null) return;
      await Api().reviewWardenFeeReceipt(
        receiptId: receiptId,
        status: 'verified',
        note: 'Verified by warden after receipt review.',
        paymentMethod: approval.$1,
        paidAt: approval.$2,
      );
      await _load();
      if (mounted) _mobileToast(context, 'Receipt verified.');
    } catch (error) {
      if (mounted)
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
    }
  }

  @override
  Widget build(BuildContext context) {
    final currentMonthExists = _records.any(
      (record) =>
          record['billing_month']?.toString().split('T').first == _currentMonth,
    );
    return _WardenPage(
      title: 'Resident Rent Details',
      hostelName: widget.hostelName,
      child: RefreshIndicator(
        onRefresh: _load,
        child: ListView(
          physics: const AlwaysScrollableScrollPhysics(
            parent: BouncingScrollPhysics(),
          ),
          padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
          children: [
            _GlassCard(
              child: Row(
                children: [
                  CircleAvatar(
                    radius: 25,
                    backgroundColor: _teal.withOpacity(0.2),
                    child: Text(
                      widget.studentName.isEmpty
                          ? 'S'
                          : widget.studentName[0].toUpperCase(),
                      style: GoogleFonts.dmSans(
                        color: _mint,
                        fontWeight: FontWeight.w800,
                      ),
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          widget.studentName,
                          style: GoogleFonts.dmSans(
                            color: Colors.white,
                            fontWeight: FontWeight.w800,
                            fontSize: 16,
                          ),
                        ),
                        const SizedBox(height: 4),
                        Text(
                          _allocationDetail(
                            floor: widget.floor,
                            room: widget.room,
                            bed: widget.bed,
                          ),
                          style: GoogleFonts.dmSans(
                            color: Colors.white60,
                            fontSize: 9,
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 12),
            if (!currentMonthExists) ...[
              OutlinedButton.icon(
                onPressed: _setUpCurrentMonth,
                icon: const Icon(Icons.add_card_outlined),
                label: const Text('Set up current-month rent'),
                style: OutlinedButton.styleFrom(
                  foregroundColor: _mint,
                  side: BorderSide(color: _mint.withOpacity(0.55)),
                ),
              ),
              const SizedBox(height: 12),
            ],
            Text(
              'All months & years',
              style: GoogleFonts.dmSans(
                color: Colors.white,
                fontWeight: FontWeight.w800,
                fontSize: 13,
              ),
            ),
            const SizedBox(height: 9),
            if (_loading)
              const Padding(
                padding: EdgeInsets.all(32),
                child: Center(child: CircularProgressIndicator()),
              )
            else if (_error != null)
              Padding(
                padding: const EdgeInsets.all(24),
                child: Column(
                  children: [
                    Text(
                      'Could not load rent history.',
                      style: GoogleFonts.dmSans(color: Colors.white70),
                    ),
                    TextButton(onPressed: _load, child: const Text('Retry')),
                  ],
                ),
              )
            else if (_records.isEmpty)
              Padding(
                padding: const EdgeInsets.all(24),
                child: Text(
                  'No rent record yet.',
                  textAlign: TextAlign.center,
                  style: GoogleFonts.dmSans(color: Colors.white60),
                ),
              )
            else
              ..._records.map(_historyCard),
          ],
        ),
      ),
    );
  }

  Widget _historyCard(Map<String, dynamic> record) {
    final remaining = _amount(record['remaining_amount']);
    final paid = remaining <= 0;
    final paidLate = paid && (record['paid_late'] == true || record['paid_late']?.toString().toLowerCase() == 'true');
    final receiptSubmitted = record['receipt_status'] == 'submitted';
    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: _GlassCard(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Expanded(
                  child: Text(
                    _monthLabel(record['billing_month']),
                    style: GoogleFonts.dmSans(
                      color: Colors.white,
                      fontWeight: FontWeight.w800,
                    ),
                  ),
                ),
                _historyStatus(paid ? (paidLate ? 'Paid late' : 'Paid') : 'Due', paid && !paidLate ? _mint : _orange),
              ],
            ),
            const SizedBox(height: 10),
            Row(
              children: [
                _historyAmount('Rent', _money(record['invoice_amount'])),
                _historyAmount('Paid', _money(record['paid_amount'])),
                _historyAmount('Balance', _money(remaining)),
              ],
            ),
            if (record['latest_cash_payment_id'] != null) ...[
              const SizedBox(height: 9),
              Text(
                'Cash received: ${record['latest_cash_received_on']?.toString().split('T').first ?? '—'}',
                style: GoogleFonts.dmSans(color: Colors.white60, fontSize: 9),
              ),
            ],
            if (record['receipt_id'] != null) ...[
              const SizedBox(height: 8),
              Row(
                children: [
                  Icon(Icons.receipt_long_outlined, color: _mint, size: 16),
                  const SizedBox(width: 6),
                  Expanded(
                    child: Text(
                      'Resident receipt · ${record['receipt_status']}',
                      style: GoogleFonts.dmSans(
                        color: Colors.white70,
                        fontSize: 9,
                      ),
                    ),
                  ),
                  TextButton(
                    onPressed: () => _viewReceipt(record),
                    child: const Text('View'),
                  ),
                ],
              ),
            ],
            const SizedBox(height: 10),
            Row(
              children: [
                if (receiptSubmitted) ...[
                  Expanded(
                    child: OutlinedButton(
                      onPressed: () => _verifyReceipt(record),
                      style: OutlinedButton.styleFrom(foregroundColor: _mint),
                      child: const Text('Verify receipt'),
                    ),
                  ),
                  const SizedBox(width: 8),
                ],
                Expanded(
                  child: ElevatedButton.icon(
                    onPressed: paid && record['latest_cash_payment_id'] == null
                        ? null
                        : () => _recordCash(record),
                    icon: Icon(
                      record['latest_cash_payment_id'] == null
                          ? Icons.payments_outlined
                          : Icons.edit_outlined,
                      size: 16,
                    ),
                    label: Text(
                      record['latest_cash_payment_id'] == null
                          ? 'Mark as Paid'
                          : 'Edit cash',
                    ),
                    style: ElevatedButton.styleFrom(
                      backgroundColor: _teal,
                      foregroundColor: Colors.white,
                      disabledBackgroundColor: _teal.withOpacity(0.25),
                      elevation: 0,
                    ),
                  ),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _historyAmount(String label, String value) => Expanded(
    child: Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          label,
          style: GoogleFonts.dmSans(color: Colors.white60, fontSize: 8),
        ),
        const SizedBox(height: 2),
        Text(
          value,
          style: GoogleFonts.dmSans(
            color: Colors.white,
            fontWeight: FontWeight.w700,
            fontSize: 10,
          ),
        ),
      ],
    ),
  );

  Widget _historyStatus(String text, Color color) => Container(
    padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
    decoration: BoxDecoration(
      color: color.withOpacity(0.14),
      borderRadius: BorderRadius.circular(20),
    ),
    child: Text(
      text,
      style: GoogleFonts.dmSans(
        color: color,
        fontSize: 8,
        fontWeight: FontWeight.w800,
      ),
    ),
  );
}

class WardenEmptyBedsScreen extends StatefulWidget {
  final String hostelName;

  const WardenEmptyBedsScreen({super.key, required this.hostelName});

  @override
  State<WardenEmptyBedsScreen> createState() => _WardenEmptyBedsScreenState();
}

class _WardenEmptyBedsScreenState extends State<WardenEmptyBedsScreen> {
  // Empty beds now come from real room/bed/booking data (GET /api/warden/empty-beds).
  @override
  Widget build(BuildContext context) => WardenEmptyBedsView(hostelName: widget.hostelName);
}

class WardenChatScreen extends StatefulWidget {
  final String hostelName;

  const WardenChatScreen({super.key, required this.hostelName});

  @override
  State<WardenChatScreen> createState() => _WardenChatScreenState();
}

class _WardenChatScreenState extends State<WardenChatScreen> {
  List<Map<String, dynamic>> _chats = [];
  final _searchCtrl = TextEditingController();
  String _recipientFilter = 'All';
  String? _floorFilter;
  String? _roomFilter;
  bool _loading = true;
  String? _error;

  @override
  void initState() {
    super.initState();
    _loadContacts();
  }

  Future<void> _loadContacts() async {
    try {
      final rows = await Api().getWardenChatContacts();
      if (!mounted) return;
      setState(() {
        _chats = rows
            .whereType<Map>()
            .map((row) => Map<String, dynamic>.from(row))
            .toList();
        _loading = false;
      });
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _loading = false;
        _error = error.toString().replaceFirst('Exception: ', '');
      });
    }
  }

  @override
  void dispose() { _searchCtrl.dispose(); super.dispose(); }

  List<Map<String, dynamic>> get _visibleChats {
    final search = _searchCtrl.text.trim().toLowerCase();
    return _chats.where((chat) {
      final type = '${chat['recipient_type'] ?? 'student'}';
      final matchesType = _recipientFilter == 'All' ||
          (_recipientFilter == 'Residents' && type == 'student') ||
          (_recipientFilter == 'Guardians' && type == 'parent');
      final matchesFloor = _floorFilter == null ||
          '${chat['floor_label'] ?? ''}' == _floorFilter;
      final matchesRoom = _roomFilter == null ||
          '${chat['room_number'] ?? ''}' == _roomFilter;
      final haystack = '${chat['name'] ?? ''} ${chat['floor_label'] ?? ''} ${chat['room_number'] ?? ''}'.toLowerCase();
      return matchesType && matchesFloor && matchesRoom &&
          (search.isEmpty || haystack.contains(search));
    }).toList();
  }

  List<String> get _chatFloors => _chats
      .map((chat) => '${chat['floor_label'] ?? ''}'.trim())
      .where((value) => value.isNotEmpty)
      .toSet()
      .toList()..sort();

  List<String> get _chatRooms => _chats
      .where((chat) => _floorFilter == null || '${chat['floor_label'] ?? ''}' == _floorFilter)
      .map((chat) => '${chat['room_number'] ?? ''}'.trim())
      .where((value) => value.isNotEmpty)
      .toSet()
      .toList()..sort();

  Future<void> _openChat(Map<String, dynamic> chat) async {
    final studentId = int.tryParse(chat['student_id'].toString());
    if (studentId == null) return;
    try {
      final isParent = chat['recipient_type'] == 'parent';
      final result = await Api().openWardenConversation(
        studentId: studentId,
        recipientType: isParent ? 'parent' : 'student',
        parentUserId: isParent ? int.tryParse('${chat['recipient_id']}') : null,
      );
      final conversation = Map<String, dynamic>.from(
        result['conversation'] as Map,
      );
      final conversationId = int.tryParse(conversation['id'].toString());
      if (conversationId == null || !mounted) return;
      await Navigator.push(
        context,
        MaterialPageRoute(
          builder: (_) => _ChatDetailScreen(
            hostelName: widget.hostelName,
            name: chat['name'].toString(),
            type: isParent ? 'Guardian' : 'Resident',
            conversationId: conversationId,
            contacts: _visibleChats,
          ),
        ),
      );
    } catch (error) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(error.toString().replaceFirst('Exception: ', '')),
        ),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    return _WardenPage(
      title: 'Chat',
      hostelName: widget.hostelName,
      child: _loading
          ? const Center(child: CircularProgressIndicator())
          : _error != null
          ? Center(
              child: TextButton(
                onPressed: _loadContacts,
                child: const Text('Retry'),
              ),
            )
          : Column(children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 4, 16, 8),
              child: TextField(
                controller: _searchCtrl,
                onChanged: (_) => setState(() {}),
                style: const TextStyle(color: Colors.white),
                decoration: _inputDecoration('Search name, floor or room', icon: Icons.search_rounded),
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
              child: Row(children: [
                Expanded(child: _chatLocationDropdown(
                  value: _floorFilter,
                  label: 'All floors',
                  values: _chatFloors,
                  onChanged: (value) => setState(() {
                    _floorFilter = value;
                    if (_roomFilter != null && !_chatRooms.contains(_roomFilter)) _roomFilter = null;
                  }),
                )),
                const SizedBox(width: 8),
                Expanded(child: _chatLocationDropdown(
                  value: _roomFilter,
                  label: 'All rooms',
                  values: _chatRooms,
                  onChanged: (value) => setState(() => _roomFilter = value),
                )),
              ]),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
              child: Row(children: ['All','Residents','Guardians'].map((filter) => Expanded(child: Padding(padding: EdgeInsets.only(right: filter == 'Guardians' ? 0 : 7), child: _filterButton(filter)))).toList()),
            ),
            Expanded(child: ListView.separated(
              physics: const BouncingScrollPhysics(),
              padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
              itemCount: _visibleChats.length,
              separatorBuilder: (_, __) => const SizedBox(height: 9),
              itemBuilder: (_, index) {
                final chat = _visibleChats[index];

                final name = chat['name'].toString();
                final isParent = chat['recipient_type'] == 'parent';
                final childName = chat['student_name']?.toString().trim() ?? '';

                return InkWell(
                  onTap: () {
                    _openChat(chat);
                  },
                  borderRadius: BorderRadius.circular(20),
                  child: _GlassCard(
                    child: Row(
                      children: [
                        // Round 20: every row shows the person's initials.
                        CircleAvatar(
                          radius: 22,
                          backgroundColor: _teal.withOpacity(0.20),
                          child: Text(_chatInitials(name), style: GoogleFonts.dmSans(color: _mint, fontWeight: FontWeight.w800)),
                        ),

                        const SizedBox(width: 11),

                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                name,
                                style: GoogleFonts.dmSans(
                                  color: Colors.white,
                                  fontWeight: FontWeight.w800,
                                ),
                              ),

                              const SizedBox(height: 3),

                              Text(
                                '${isParent ? 'Guardian of ${childName.isEmpty ? 'resident' : childName} · ' : 'Resident · '}${_allocationDetail(floor: chat['floor_label'], room: chat['room_number'], bed: chat['bed_number'])}',
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: GoogleFonts.dmSans(
                                  color: Colors.white.withOpacity(0.5),
                                  fontSize: 9,
                                ),
                              ),
                            ],
                          ),
                        ),

                        Icon(Icons.chevron_right_rounded, color: _mint),
                      ],
                    ),
                  ),
                );
              },
            )),
          ]),
    );
  }

  Widget _filterButton(String label) => OutlinedButton(
    onPressed: () => setState(() => _recipientFilter = label),
    style: OutlinedButton.styleFrom(
      foregroundColor: _recipientFilter == label ? Colors.white : Colors.white70,
      backgroundColor: _recipientFilter == label ? _teal : Colors.transparent,
      side: BorderSide(color: _mint.withOpacity(.4)),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
    ),
    child: Text(label, style: GoogleFonts.dmSans(fontSize: 10, fontWeight: FontWeight.w700)),
  );

  Widget _chatLocationDropdown({required String? value, required String label, required List<String> values, required ValueChanged<String?> onChanged}) => DropdownButtonFormField<String>(
    value: value,
    isExpanded: true,
    dropdownColor: const Color(0xFF063E40),
    style: GoogleFonts.dmSans(color: Colors.white, fontSize: 10, fontWeight: FontWeight.w700),
    decoration: _inputDecoration(label, icon: Icons.layers_outlined).copyWith(contentPadding: const EdgeInsets.symmetric(horizontal: 10, vertical: 2)),
    iconEnabledColor: _mint,
    items: [
      DropdownMenuItem<String>(value: null, child: Text(label)),
      ...values.map((entry) => DropdownMenuItem<String>(value: entry, child: Text(entry, overflow: TextOverflow.ellipsis))),
    ],
    onChanged: onChanged,
  );
}

class _ChatDetailScreen extends StatefulWidget {
  final String hostelName;
  final String name;
  final String type;
  final int conversationId;
  final List<Map<String, dynamic>> contacts;

  const _ChatDetailScreen({
    required this.hostelName,
    required this.name,
    required this.type,
    required this.conversationId,
    required this.contacts,
  });

  @override
  State<_ChatDetailScreen> createState() => _ChatDetailScreenState();
}

class _ChatDetailScreenState extends State<_ChatDetailScreen> {
  final _messageCtrl = TextEditingController();

  final _scrollController = ScrollController();
  List<Map<String, dynamic>> _messages = [];
  bool _loading = true;
  bool _sending = false;
  late int _conversationId;
  late String _activeName;
  late String _activeType;

  @override
  void initState() {
    super.initState();
    _conversationId = widget.conversationId;
    _activeName = widget.name;
    _activeType = widget.type;
    _loadMessages();
  }

  Future<void> _loadMessages() async {
    try {
      final rows = await Api().getWardenMessages(_conversationId);
      if (!mounted) return;
      setState(() {
        _messages = rows.whereType<Map>().map((row) {
          final message = Map<String, dynamic>.from(row);
          return {
            'id': message['id'],
            'me': message['is_mine'] == true,
            'text': message['body'] ?? '',
            'audio_data': message['audio_data'],
            'audio_mime': message['audio_mime'],
            'attachments': message['attachments'] ?? const [],
            'createdAt': message['created_at'],
          };
        }).toList();
        _loading = false;
      });
      _scrollToBottom();
    } catch (_) {
      if (mounted) setState(() => _loading = false);
    }
  }

  @override
  void dispose() {
    _messageCtrl.dispose();
    _scrollController.dispose();
    super.dispose();
  }

  Future<void> _send() async {
    final text = _messageCtrl.text.trim();

    if (text.isEmpty || _sending) {
      return;
    }
    setState(() => _sending = true);
    try {
      final response = await Api().sendWardenMessage(
        conversationId: _conversationId,
        message: text,
      );
      final rawMessage = Map<String, dynamic>.from(response['message'] as Map);
      if (!mounted) return;
      setState(() {
        _messages.add({
          'me': rawMessage['is_mine'] == true,
          'text': rawMessage['body'] ?? text,
          'createdAt': rawMessage['created_at'],
        });
        _sending = false;
      });
      _messageCtrl.clear();
      _scrollToBottom();
    } catch (error) {
      if (!mounted) return;
      setState(() => _sending = false);
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(error.toString().replaceFirst('Exception: ', '')),
        ),
      );
    }
  }

  Future<void> _sendVoice(String audioData, String audioMime) async {
    if (_sending) return;
    setState(() => _sending = true);
    try {
      final response = await Api().sendWardenMessage(
        conversationId: _conversationId,
        message: 'Voice message',
        audioData: audioData,
        audioMime: audioMime,
      );
      final raw = Map<String, dynamic>.from(response['message'] as Map);
      if (!mounted) return;
      setState(() {
        _messages.add({'me': raw['is_mine'] == true, 'text': 'Voice message', 'audio_data': raw['audio_data'] ?? audioData, 'audio_mime': raw['audio_mime'] ?? audioMime, 'createdAt': raw['created_at']});
        _sending = false;
      });
      _scrollToBottom();
    } catch (error) {
      if (!mounted) return;
      setState(() => _sending = false);
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))));
    }
  }

  Future<void> _sendAttachments(List<ChatUploadFile> files, String caption) async {
    if (_sending || files.isEmpty) return;
    setState(() => _sending = true);
    try {
      final body = caption.trim().isNotEmpty
          ? caption.trim()
          : 'Shared ${files.length} attachment${files.length == 1 ? '' : 's'}';
      final response = await Api().sendWardenMessage(
        conversationId: _conversationId,
        message: body,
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
      await _loadMessages();
    } catch (error) {
      if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))));
      rethrow;
    } finally {
      if (mounted) setState(() => _sending = false);
    }
  }

  void _scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!_scrollController.hasClients) {
        return;
      }

      _scrollController.animateTo(
        _scrollController.position.maxScrollExtent,
        duration: const Duration(milliseconds: 250),
        curve: Curves.easeOut,
      );
    });
  }

  DateTime _messageDate(Map<String, dynamic> message) =>
      DateTime.tryParse('${message['createdAt'] ?? ''}')?.toLocal() ?? DateTime.now();

  String _dayLabel(DateTime date) {
    final today = DateTime.now();
    final day = DateTime(date.year, date.month, date.day);
    final todayDay = DateTime(today.year, today.month, today.day);
    if (day == todayDay) return 'Today';
    if (day == todayDay.subtract(const Duration(days: 1))) return 'Yesterday';
    const months = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
    return '${date.day} ${months[date.month - 1]} ${date.year}';
  }

  String _timeLabel(DateTime date) {
    final hour = date.hour % 12 == 0 ? 12 : date.hour % 12;
    return '$hour:${date.minute.toString().padLeft(2, '0')} ${date.hour >= 12 ? 'PM' : 'AM'}';
  }

  Future<void> _selectContact(Map<String, dynamic> chat) async {
    final studentId = int.tryParse('${chat['student_id'] ?? ''}');
    if (studentId == null) return;
    final parent = chat['recipient_type'] == 'parent';
    try {
      final result = await Api().openWardenConversation(
        studentId: studentId,
        recipientType: parent ? 'parent' : 'student',
        parentUserId: parent ? int.tryParse('${chat['recipient_id']}') : null,
      );
      final conversation = Map<String, dynamic>.from(result['conversation'] as Map);
      final id = int.tryParse('${conversation['id']}');
      if (id == null || !mounted) return;
      setState(() {
        _conversationId = id;
        _activeName = '${chat['name'] ?? 'Contact'}';
        _activeType = parent ? 'Guardian' : 'Resident';
        _loading = true;
      });
      await _loadMessages();
    } catch (error) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))));
    }
  }

  Future<void> _chooseMobileContact() async {
    await showModalBottomSheet<void>(
      context: context,
      backgroundColor: const Color(0xFF063E40),
      shape: const RoundedRectangleBorder(borderRadius: BorderRadius.vertical(top: Radius.circular(24))),
      builder: (sheetContext) => SafeArea(child: SizedBox(
        height: MediaQuery.sizeOf(sheetContext).height * .7,
        child: Column(children: [
          Padding(padding: const EdgeInsets.fromLTRB(20, 16, 20, 10), child: Row(children: [Icon(Icons.forum_rounded, color: _mint), const SizedBox(width: 10), Text('Choose a conversation', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w800))])),
          Expanded(child: ListView.builder(
            itemCount: widget.contacts.length,
            itemBuilder: (_, index) {
              final contact = widget.contacts[index];
              final parent = contact['recipient_type'] == 'parent';
              final name = '${contact['name'] ?? 'Contact'}';
              return ListTile(
                leading: CircleAvatar(backgroundColor: _teal.withOpacity(.2), child: Icon(parent ? Icons.family_restroom_rounded : Icons.person_rounded, color: _mint)),
                title: Text(name, style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w700)),
                subtitle: Text(parent ? 'Guardian · ${contact['student_name'] ?? 'Resident'}' : 'Student · ${_allocationDetail(floor: contact['floor_label'], room: contact['room_number'], bed: contact['bed_number'])}', style: GoogleFonts.dmSans(color: Colors.white60, fontSize: 10)),
                onTap: () { Navigator.pop(sheetContext); _selectContact(contact); },
              );
            },
          )),
        ]),
      )),
    );
  }

  @override
  Widget build(BuildContext context) {
    return _WardenPage(
      title: _activeName,
      hostelName: '$_activeType · ${widget.hostelName}',
      webMaxWidth: null,
      child: LayoutBuilder(builder: (context, constraints) {
        final wide = constraints.maxWidth >= 920;
        final conversation = Column(
        children: [
          if (!wide)
            Padding(
              padding: const EdgeInsets.fromLTRB(14, 6, 14, 4),
              child: Align(
                alignment: Alignment.centerLeft,
                child: OutlinedButton.icon(
                  onPressed: _chooseMobileContact,
                  icon: const Icon(Icons.people_alt_outlined, size: 17),
                  label: Text('Switch conversation', style: GoogleFonts.dmSans(fontSize: 11, fontWeight: FontWeight.w700)),
                  style: OutlinedButton.styleFrom(foregroundColor: _mint, side: BorderSide(color: _mint.withOpacity(.35)), shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14))),
                ),
              ),
            ),
          Expanded(
            child: ListView.builder(
              controller: _scrollController,
              physics: const BouncingScrollPhysics(),
              padding: const EdgeInsets.fromLTRB(16, 6, 16, 12),
              itemCount: _loading ? 0 : _messages.length,
              itemBuilder: (_, index) {
                final message = _messages[index];

                final me = message['me'] == true;
                final date = _messageDate(message);
                final text = message['text']?.toString() ?? '';
                final showDay = index == 0 ||
                    _messageDate(_messages[index - 1]).day != date.day ||
                    _messageDate(_messages[index - 1]).month != date.month ||
                    _messageDate(_messages[index - 1]).year != date.year;

                return Column(children: [
                  if (showDay)
                    Padding(
                      padding: const EdgeInsets.symmetric(vertical: 10),
                      child: Text(_dayLabel(date), style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 9, fontWeight: FontWeight.w700)),
                    ),
                  Align(
                  alignment: me ? Alignment.centerRight : Alignment.centerLeft,
                  child: Container(
                    constraints: const BoxConstraints(maxWidth: 420),
                    margin: const EdgeInsets.only(bottom: 8),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 12,
                      vertical: 10,
                    ),
                    decoration: BoxDecoration(
                      color: me ? _teal : _glass,
                      borderRadius: BorderRadius.circular(16),
                      border: me
                          ? null
                          : Border.all(color: Colors.white.withOpacity(0.10)),
                    ),
                    child: Column(crossAxisAlignment: CrossAxisAlignment.end, children: [
                      if (message['audio_data'] != null)
                        VoiceMessageBubble(audioData: '${message['audio_data']}', mimeType: '${message['audio_mime'] ?? 'audio/webm'}', darkSurface: !me),
                      if (message['audio_data'] == null || text != 'Voice message')
                        Text(text, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 14, height: 1.4)),
                      for (final raw in (message['attachments'] as List? ?? const []))
                        if (raw is Map) ChatAttachmentView(attachment: Map<String, dynamic>.from(raw), hostelChat: false, darkSurface: true),
                      const SizedBox(height: 3),
                      Text(_timeLabel(date), style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 8)),
                    ]),
                  ),
                ),
                ]);
              },
            ),
          ),

          SafeArea(top: false, child: ChatComposer(
            sending: _sending,
            hint: 'Write a message…',
            onSendText: (text) async {
              _messageCtrl.text = text;
              await _send();
            },
            onSendVoice: _sendVoice,
            onSendAttachments: _sendAttachments,
          )),
        ],
      );
      if (!wide) return conversation;
      return Row(children: [
        SizedBox(width: 290, child: Container(
          color: Colors.black.withOpacity(.18),
          child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            Padding(padding: const EdgeInsets.fromLTRB(18, 22, 18, 3), child: Text('Messages', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 20, fontWeight: FontWeight.w800))),
            Padding(padding: const EdgeInsets.fromLTRB(18, 0, 18, 16), child: Text('Residents and their families', style: GoogleFonts.dmSans(color: Colors.white54, fontSize: 10))),
            Expanded(child: ListView.builder(
              padding: const EdgeInsets.symmetric(horizontal: 10),
              itemCount: widget.contacts.length,
              itemBuilder: (_, index) {
                final contact = widget.contacts[index];
                final isParent = contact['recipient_type'] == 'parent';
                final name = '${contact['name'] ?? 'Contact'}';
                final selected = name == _activeName && (isParent ? 'Guardian' : 'Resident') == _activeType;
                final studentName = '${contact['student_name'] ?? ''}'.trim();
                final subtitle = isParent ? 'Guardian of ${studentName.isEmpty ? 'student' : studentName}' : _allocationDetail(floor: contact['floor_label'], room: contact['room_number'], bed: contact['bed_number']);
                return Padding(padding: const EdgeInsets.only(bottom: 5), child: Material(
                  color: selected ? _teal.withOpacity(.34) : Colors.white.withOpacity(.035),
                  borderRadius: BorderRadius.circular(15),
                  child: InkWell(onTap: () => _selectContact(contact), borderRadius: BorderRadius.circular(15), child: Padding(padding: const EdgeInsets.all(11), child: Row(children: [
                    CircleAvatar(radius: 20, backgroundColor: _mint.withOpacity(.14), child: Icon(isParent ? Icons.family_restroom_rounded : Icons.person_rounded, color: _mint, size: 19)),
                    const SizedBox(width: 10),
                    Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [Text(name, maxLines: 1, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 11, fontWeight: FontWeight.w800)), const SizedBox(height: 3), Text(subtitle, maxLines: 1, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: Colors.white54, fontSize: 9))])),
                    if (selected) Icon(Icons.circle, size: 8, color: _mint),
                  ]))),
                ));
              },
            )),
          ]),
        )),
        VerticalDivider(width: 1, color: _mint.withOpacity(.12)),
        Expanded(child: conversation),
      ]);
      }),
    );
  }
}

// =============================================================================
// 9. CLEANING SCHEDULE
// =============================================================================

class WardenCleaningScheduleScreen extends StatefulWidget {
  final String hostelName;

  const WardenCleaningScheduleScreen({super.key, required this.hostelName});

  @override
  State<WardenCleaningScheduleScreen> createState() =>
      _WardenCleaningScheduleScreenState();
}

class _WardenCleaningScheduleScreenState
    extends State<WardenCleaningScheduleScreen> {
  List<Map<String, dynamic>> _schedules = [];
  bool _loading = true;

  DateTime get _pakistanNow =>
      DateTime.now().toUtc().add(const Duration(hours: 5));

  String get _pakistanDateLabel {
    final date = _pakistanNow;
    return '${date.year.toString().padLeft(4, '0')}-${date.month.toString().padLeft(2, '0')}-${date.day.toString().padLeft(2, '0')}';
  }

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final rows = await Api().getCleaningSchedule();
      if (!mounted) return;
      final today = _pakistanNow;
      const weekdays = [
        'Monday',
        'Tuesday',
        'Wednesday',
        'Thursday',
        'Friday',
        'Saturday',
        'Sunday',
      ];
      setState(() {
        _schedules = rows.whereType<Map>().where((row) {
          final date = row['scheduled_date']?.toString().split('T').first;
          final area = row['area']?.toString();
          final shift = row['shift']?.toString();
          final isTemporaryTestRecord = date == '2026-11-21' &&
              ((area == 'Bathroom' && shift == '11:00 AM') ||
                  (area == 'Floor 1 · Room 1' && shift == '10:00 AM'));
          return !isTemporaryTestRecord;
        }).map((row) {
          final item = Map<String, dynamic>.from(row);
          return {
            ...item,
            'day': weekdays[today.weekday - 1],
            'display_date': _pakistanDateLabel,
            'completed': item['status'] == 'completed',
          };
        }).toList();
        _loading = false;
      });
    } catch (error) {
      if (mounted) {
        setState(() => _loading = false);
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
      }
    }
  }

  Future<void> _addSchedule() async {
    final result = await Navigator.push<Map<String, dynamic>>(
      context,
      MaterialPageRoute(
        builder: (_) =>
            _AddCleaningScheduleScreen(hostelName: widget.hostelName),
      ),
    );

    if (!mounted || result == null) {
      return;
    }

    _mobileToast(context, 'Cleaning schedule added.');
    await _load();
  }

  @override
  Widget build(BuildContext context) {
    return _WardenPage(
      title: 'Cleaning Schedule',
      hostelName: widget.hostelName,
      // Round 20: the Add button sits at the bottom right of the centred page.
      child: Stack(children: [
        Positioned.fill(child: ListView.separated(
        physics: const BouncingScrollPhysics(),
        padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
        itemCount: _loading
            ? 1
            : _schedules.isEmpty
            ? 1
            : _schedules.length,
        separatorBuilder: (_, __) => const SizedBox(height: 9),
        itemBuilder: (_, index) {
          if (_loading)
            return const Padding(
              padding: EdgeInsets.all(28),
              child: Center(child: CircularProgressIndicator()),
            );
          if (_schedules.isEmpty)
            return _emptyMessage('No cleaning schedule has been added.');
          final schedule = _schedules[index];

          final completed = schedule['completed'] == true;

          return _GlassCard(
            child: Column(
              children: [
                Row(
                  children: [
                    Container(
                      width: 44,
                      height: 44,
                      decoration: BoxDecoration(
                        color: _teal.withOpacity(0.15),
                        borderRadius: BorderRadius.circular(13),
                      ),
                      child: Icon(
                        Icons.cleaning_services_rounded,
                        color: _mint,
                      ),
                    ),

                    const SizedBox(width: 11),

                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            schedule['day'].toString(),
                            style: GoogleFonts.dmSans(
                              color: Colors.white,
                              fontWeight: FontWeight.w800,
                            ),
                          ),

                          Text(
                            schedule['display_date']?.toString() ?? '',
                            style: GoogleFonts.dmSans(
                              color: Colors.white.withOpacity(0.58),
                              fontSize: 8,
                            ),
                          ),

                          Text(
                            schedule['area'].toString(),
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: GoogleFonts.dmSans(
                              color: Colors.white.withOpacity(0.5),
                              fontSize: 9,
                            ),
                          ),

                          Text(
                            schedule['shift'].toString(),
                            style: GoogleFonts.dmSans(
                              color: _mint,
                              fontSize: 8,
                            ),
                          ),
                        ],
                      ),
                    ),

                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 9,
                        vertical: 5,
                      ),
                      decoration: BoxDecoration(
                        color: completed
                            ? _green.withOpacity(0.15)
                            : _orange.withOpacity(0.15),
                        borderRadius: BorderRadius.circular(10),
                      ),
                      child: Text(
                        completed ? 'Completed' : 'Pending',
                        style: GoogleFonts.dmSans(
                          color: completed ? _green : _orange,
                          fontSize: 8,
                          fontWeight: FontWeight.w800,
                        ),
                      ),
                    ),
                  ],
                ),

                if (!completed) ...[
                  const SizedBox(height: 10),

                  SizedBox(
                    width: double.infinity,
                    child: OutlinedButton.icon(
                      onPressed: () async {
                        try {
                          await Api().updateCleaningSchedule(
                            scheduleId: int.parse(schedule['id'].toString()),
                            status: 'completed',
                          );
                          if (!mounted) return;
                          _mobileToast(context, 'Cleaning marked complete.');
                          await _load();
                        } catch (error) {
                          if (mounted)
                            _mobileToast(
                              context,
                              error.toString().replaceFirst('Exception: ', ''),
                              error: true,
                            );
                        }
                      },
                      icon: const Icon(
                        Icons.check_circle_outline_rounded,
                        size: 17,
                      ),
                      label: const Text('Mark Complete'),
                      style: OutlinedButton.styleFrom(
                        foregroundColor: _mint,
                        side: BorderSide(color: _mint.withOpacity(0.35)),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(13),
                        ),
                      ),
                    ),
                  ),
                ],
              ],
            ),
          );
        },
      )),
        Positioned(
          right: 18,
          bottom: 18,
          child: FloatingActionButton.extended(
            backgroundColor: _teal,
            foregroundColor: Colors.white,
            onPressed: _addSchedule,
            icon: const Icon(Icons.add_rounded),
            label: const Text('Add Schedule'),
          ),
        ),
      ]),
    );
  }
}

class _AddCleaningScheduleScreen extends StatefulWidget {
  final String hostelName;

  const _AddCleaningScheduleScreen({required this.hostelName});

  @override
  State<_AddCleaningScheduleScreen> createState() =>
      _AddCleaningScheduleScreenState();
}

class _AddCleaningScheduleScreenState
    extends State<_AddCleaningScheduleScreen> {
  String _locationType = 'Room';
  String? _floor;
  String? _room;
  String? _area;
  TimeOfDay? _time;
  String _shift = '';
  List<Map<String, dynamic>> _rooms = [];
  List<String> _areas = [];
  bool _loadingRooms = true;

  @override
  void initState() {
    super.initState();
    _loadRooms();
  }

  Future<void> _loadRooms() async {
    try {
      final data = await Future.wait([Api().getWardenRooms(), Api().getWardenCleaningAreas()]);
      final rows = data[0] as List<dynamic>;
      final areas = data[1] as List<dynamic>;
      if (!mounted) return;
      setState(() {
        _rooms = rows
            .whereType<Map>()
            .map((row) => Map<String, dynamic>.from(row))
            .toList();
        _areas = areas.map((area) => area.toString().trim()).where((area) => area.isNotEmpty).toList();
        _loadingRooms = false;
      });
    } catch (error) {
      if (mounted) {
        setState(() => _loadingRooms = false);
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
      }
    }
  }

  List<String> get _floors =>
      _rooms
          .map((room) => room['floor_label']?.toString() ?? '')
          .where((floor) => floor.isNotEmpty)
          .toSet()
          .toList()
        ..sort();

  List<String> get _roomsForFloor =>
      _rooms
          .where(
            (room) =>
                _floor == null || room['floor_label']?.toString() == _floor,
          )
          .map((room) => room['room_number']?.toString() ?? '')
          .where((room) => room.isNotEmpty)
          .toSet()
          .toList()
        ..sort();

  @override
  void dispose() {
    super.dispose();
  }

  Future<void> _save() async {
    final location = _locationType == 'Room'
        ? (_floor == null || _room == null ? '' : '$_floor · Room $_room')
        : (_area ?? '');
    if (_floor == null || location.isEmpty || _time == null) {
      _mobileToast(
        context,
        'Select the floor, location and cleaning time.',
        error: true,
      );
      return;
    }

    try {
      await Api().createCleaningSchedule(
        area: location,
        floorLabel: _floor!,
        locationType: _locationType.toLowerCase(),
        shift: _time!.format(context),
      );
      if (mounted) Navigator.pop(context, <String, dynamic>{'saved': true});
    } catch (error) {
      if (mounted)
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
    }
  }

  Future<void> _addCustomArea() async {
    final controller = TextEditingController();
    final value = await showDialog<String>(context: context, builder: (dialogContext) => AlertDialog(title: const Text('Add custom area'), content: TextField(controller: controller, maxLength: 80, decoration: const InputDecoration(hintText: 'e.g. Laundry room')), actions: [TextButton(onPressed: () => Navigator.pop(dialogContext), child: const Text('Cancel')), FilledButton(onPressed: () => Navigator.pop(dialogContext, controller.text.trim()), child: const Text('Add'))]));
    controller.dispose();
    if (value == null || value.length < 2) return;
    setState(() { if (!_areas.contains(value)) _areas.add(value); _area = value; });
  }

  @override
  Widget build(BuildContext context) {
    const weekdays = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
    final now = DateTime.now().toUtc().add(const Duration(hours: 5));
    final todayName = weekdays[now.weekday - 1];
    final todayLabel =
        '${now.day.toString().padLeft(2, '0')}/${now.month.toString().padLeft(2, '0')}/${now.year}';
    return _WardenPage(
      title: "Add Today's Cleaning\nSchedule — $todayName",
      hostelName: widget.hostelName,
      child: SingleChildScrollView(
        physics: const BouncingScrollPhysics(),
        padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
        child: _GlassCard(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              if (_loadingRooms)
                const Padding(
                  padding: EdgeInsets.only(bottom: 12),
                  child: LinearProgressIndicator(),
                ),
              Container(
                width: double.infinity,
                padding: const EdgeInsets.symmetric(horizontal: 13, vertical: 11),
                decoration: BoxDecoration(
                  color: _teal.withOpacity(.12),
                  borderRadius: BorderRadius.circular(13),
                  border: Border.all(color: _mint.withOpacity(.24)),
                ),
                child: Row(
                  children: [
                    Icon(Icons.calendar_today_rounded, color: _mint, size: 18),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Text(
                        'Today only · $todayName, $todayLabel',
                        style: GoogleFonts.dmSans(
                          color: Colors.white,
                          fontSize: 12,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 10),
              _scheduleDropdown(
                value: _locationType,
                hint: 'Clean rooms or area?',
                icon: Icons.cleaning_services_outlined,
                items: const ['Room', 'Area'].map(_scheduleItem).toList(),
                onChanged: (value) => setState(() => _locationType = value!),
              ),

              const SizedBox(height: 10),
              if (_locationType == 'Room') ...[
                _scheduleDropdown(
                  value: _floor,
                  hint: 'Floor number',
                  icon: Icons.layers_outlined,
                  items: _floors.map((floor) => _scheduleItem(floor, floor)).toList(),
                  onChanged: (value) => setState(() { _floor = value; _room = null; }),
                ),
                const SizedBox(height: 10),
                _scheduleDropdown(
                  value: _room,
                  hint: 'Room number',
                  icon: Icons.meeting_room_outlined,
                  items: _roomsForFloor
                      .map((room) => _scheduleItem(room, 'Room $room'))
                      .toList(),
                  onChanged: (value) => setState(() => _room = value),
                ),
              ] else
                Column(children: [
                  _scheduleDropdown(value: _area, hint: _areas.isEmpty ? 'No owner-defined areas' : 'Select owner-defined area', icon: Icons.cleaning_services_outlined, items: _areas.map(_scheduleItem).toList(), onChanged: (value) => setState(() => _area = value)),
                  const SizedBox(height: 10),
                  _scheduleDropdown(value: _floor, hint: 'Select floor for this area', icon: Icons.layers_outlined, items: _floors.map((floor) => _scheduleItem(floor, floor)).toList(), onChanged: (value) => setState(() => _floor = value)),
                  Align(alignment: Alignment.centerRight, child: TextButton.icon(onPressed: _addCustomArea, icon: const Icon(Icons.add_rounded, size: 16), label: const Text('Add custom area'))),
                ]),

              const SizedBox(height: 14),

              OutlinedButton.icon(
                onPressed: () async {
                  final value = await showTimePicker(
                    context: context,
                    useRootNavigator: false,
                    initialEntryMode: TimePickerEntryMode.dial,
                    orientation: Orientation.portrait,
                    initialTime: _time ?? TimeOfDay.now(),
                  );
                  if (value != null) setState(() => _time = value);
                },
                icon: const Icon(Icons.access_time_rounded),
                label: Text(
                  _time == null
                      ? 'Select time (AM/PM)'
                      : _time!.format(context),
                ),
                style: OutlinedButton.styleFrom(
                  foregroundColor: Colors.white,
                  minimumSize: const Size.fromHeight(48),
                ),
              ),

              const SizedBox(height: 18),

              _PrimaryButton(
                text: 'Create Schedule',
                icon: Icons.cleaning_services_rounded,
                onPressed: _save,
              ),
            ],
          ),
        ),
      ),
    );
  }

  DropdownMenuItem<String> _scheduleItem(String value, [String? label]) {
    return DropdownMenuItem(
      value: value,
      child: Text(
        label ?? value,
        style: GoogleFonts.dmSans(color: Colors.white),
      ),
    );
  }

  Widget _scheduleDropdown({
    required String? value,
    required String hint,
    required IconData icon,
    required List<DropdownMenuItem<String>> items,
    required ValueChanged<String?> onChanged,
  }) {
    return DropdownButtonFormField<String>(
      value: value,
      isExpanded: true,
      dropdownColor: const Color(0xFF07393C),
      iconEnabledColor: Colors.white70,
      style: GoogleFonts.dmSans(color: Colors.white),
      hint: Text(hint, style: GoogleFonts.dmSans(color: Colors.white70)),
      decoration: _inputDecoration(hint, icon: icon),
      items: items,
      onChanged: onChanged,
    );
  }

  Widget _shiftButton(String value) {
    final selected = _shift == value;

    return Expanded(
      child: InkWell(
        onTap: () {
          setState(() {
            _shift = value;
          });
        },
        borderRadius: BorderRadius.circular(12),
        child: Container(
          height: 40,
          decoration: BoxDecoration(
            color: selected ? _teal : Colors.black.withOpacity(0.25),
            borderRadius: BorderRadius.circular(12),
            border: Border.all(
              color: selected
                  ? _mint.withOpacity(0.35)
                  : Colors.white.withOpacity(0.09),
            ),
          ),
          child: Center(
            child: Text(
              value,
              style: GoogleFonts.dmSans(
                color: Colors.white,
                fontSize: 9,
                fontWeight: FontWeight.w700,
              ),
            ),
          ),
        ),
      ),
    );
  }
}

// =============================================================================
// ROOM / BED CHANGE REQUESTS
// =============================================================================

class WardenRoomChangeRequestsScreen extends StatefulWidget {
  final String hostelName;

  const WardenRoomChangeRequestsScreen({
    super.key,
    required this.hostelName,
  });

  @override
  State<WardenRoomChangeRequestsScreen> createState() =>
      _WardenRoomChangeRequestsScreenState();
}

class _WardenRoomChangeRequestsScreenState
    extends State<WardenRoomChangeRequestsScreen> {
  bool _loading = true;
  int? _decidingRequestId;
  List<Map<String, dynamic>> _requests = [];

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final records = await Api().getWardenRoomChangeRequests();
      if (!mounted) return;
      setState(() {
        _requests = records
            .whereType<Map>()
            .map((record) => Map<String, dynamic>.from(record))
            .toList();
        _loading = false;
      });
    } catch (error) {
      if (!mounted) return;
      setState(() => _loading = false);
      _mobileToast(
        context,
        error.toString().replaceFirst('Exception: ', ''),
        error: true,
      );
    }
  }

  String _date(dynamic value) {
    final parsed = DateTime.tryParse(value?.toString() ?? '');
    if (parsed == null) return '—';
    const months = [
      'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec',
    ];
    final local = parsed.toLocal();
    return '${local.day.toString().padLeft(2, '0')} ${months[local.month - 1]} ${local.year}';
  }

  Future<void> _decide(Map<String, dynamic> request, String decision) async {
    final requestId = int.tryParse(request['id'].toString());
    if (requestId == null || _decidingRequestId != null) return;
    setState(() => _decidingRequestId = requestId);
    try {
      await Api().decideWardenRoomChangeRequest(
        requestId: requestId,
        status: decision,
      );
      if (!mounted) return;
      _mobileToast(
        context,
        decision == 'approved'
            ? 'Approved. The resident allocation has been updated.'
            : 'Request rejected.',
      );
      await _load();
    } catch (error) {
      if (mounted) {
        _mobileToast(
          context,
          error.toString().replaceFirst('Exception: ', ''),
          error: true,
        );
      }
    } finally {
      if (mounted) setState(() => _decidingRequestId = null);
    }
  }

  Widget _requestCard(Map<String, dynamic> request) {
    final requestId = int.tryParse(request['id'].toString());
    final status = (request['status'] ?? 'pending').toString().toLowerCase();
    final isPending = status == 'pending';
    final isBusy = _decidingRequestId == requestId;
    final target = 'Floor ${request['floor_label'] ?? '—'} · '
        'Room ${request['room_number'] ?? '—'} · '
        'Bed ${request['requested_bed_number'] ?? '—'}';
    final statusColor = status == 'approved'
        ? _green
        : status == 'rejected'
        ? _red
        : _orange;

    return _GlassCard(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              CircleAvatar(
                radius: 19,
                backgroundColor: _teal.withOpacity(0.30),
                child: Text(
                  (request['student_name']?.toString().trim().isNotEmpty ?? false)
                      ? request['student_name'].toString().trim()[0].toUpperCase()
                      : 'S',
                  style: GoogleFonts.dmSans(
                    color: _mint,
                    fontWeight: FontWeight.w800,
                  ),
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      request['student_name']?.toString() ?? 'Resident',
                      style: GoogleFonts.dmSans(
                        color: Colors.white,
                        fontWeight: FontWeight.w800,
                      ),
                    ),
                    const SizedBox(height: 2),
                    Text(
                      'Submitted ${_date(request['created_at'])}',
                      style: GoogleFonts.dmSans(
                        color: Colors.white70,
                        fontSize: 10,
                      ),
                    ),
                  ],
                ),
              ),
              Text(
                status.toUpperCase(),
                style: GoogleFonts.dmSans(
                  color: statusColor,
                  fontSize: 9,
                  fontWeight: FontWeight.w800,
                ),
              ),
            ],
          ),
          const SizedBox(height: 12),
          Text(
            'Requested move',
            style: GoogleFonts.dmSans(
              color: Colors.white.withOpacity(0.55),
              fontSize: 9,
              fontWeight: FontWeight.w700,
            ),
          ),
          const SizedBox(height: 3),
          Text(
            target,
            style: GoogleFonts.dmSans(
              color: _mint,
              fontWeight: FontWeight.w700,
              fontSize: 11,
            ),
          ),
          if (request['requested_roommate_name']?.toString().isNotEmpty == true) ...[
            const SizedBox(height: 5),
            Text(
              'Requested roommate: ${request['requested_roommate_name']}',
              style: GoogleFonts.dmSans(color: _mint, fontSize: 10, fontWeight: FontWeight.w700),
            ),
          ],
          const SizedBox(height: 10),
          Text(
            request['reason']?.toString() ?? 'No reason provided.',
            style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 10),
          ),
          if (isPending) ...[
            const SizedBox(height: 14),
            Row(
              children: [
                Expanded(
                  child: OutlinedButton.icon(
                    onPressed: isBusy ? null : () => _decide(request, 'rejected'),
                    icon: const Icon(Icons.close_rounded, size: 16),
                    label: const Text('Reject'),
                    style: OutlinedButton.styleFrom(
                      foregroundColor: _red,
                      side: const BorderSide(color: _red),
                    ),
                  ),
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: ElevatedButton.icon(
                    onPressed: isBusy ? null : () => _decide(request, 'approved'),
                    icon: isBusy
                        ? const SizedBox(
                            width: 14,
                            height: 14,
                            child: CircularProgressIndicator(
                              strokeWidth: 2,
                              color: Colors.white,
                            ),
                          )
                        : const Icon(Icons.check_rounded, size: 16),
                    label: const Text('Approve'),
                    style: ElevatedButton.styleFrom(
                      backgroundColor: _teal,
                      foregroundColor: Colors.white,
                    ),
                  ),
                ),
              ],
            ),
          ],
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return _WardenPage(
      title: 'Room change requests',
      hostelName: widget.hostelName,
      child: _loading
          ? const Center(child: CircularProgressIndicator())
          : RefreshIndicator(
              onRefresh: _load,
              child: _requests.isEmpty
                  ? ListView(
                      padding: const EdgeInsets.all(24),
                      children: [_emptyMessage('No room or bed change requests yet.')],
                    )
                  : ListView.separated(
                      physics: const AlwaysScrollableScrollPhysics(),
                      padding: const EdgeInsets.fromLTRB(16, 4, 16, 32),
                      itemCount: _requests.length,
                      separatorBuilder: (_, __) => const SizedBox(height: 10),
                      itemBuilder: (_, index) => _requestCard(_requests[index]),
                    ),
            ),
    );
  }
}

// =============================================================================
// EMPTY STATE
// =============================================================================

class WardenMealTimetableScreen extends StatefulWidget {
  final String hostelName;
  const WardenMealTimetableScreen({super.key, required this.hostelName});
  @override
  State<WardenMealTimetableScreen> createState() => _WardenMealTimetableScreenState();
}

class _WardenMealTimetableScreenState extends State<WardenMealTimetableScreen> {
  static const _days = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'];
  final _formKey = GlobalKey<FormState>();
  final Map<String, TextEditingController> _controllers = {};
  List<Map<String, dynamic>> _meals = [];
  int _day = DateTime.now().weekday;
  bool _loading = true, _saving = false, _editing = false;
  String? _error;

  @override
  void initState() { super.initState(); _load(); }

  Future<void> _load() async {
    try {
      final data = await Api().getWardenMealTimetable();
      final meals = (data['meals'] as List? ?? const []).whereType<Map>().map((item) => Map<String,dynamic>.from(item)).toList();
      final menu = (data['menu'] as List? ?? const []).whereType<Map>().map((item) => Map<String,dynamic>.from(item)).toList();
      for (final entry in menu) {
        final key = '${entry['day_of_week']}:${entry['meal_key']}';
        (_controllers[key] ??= TextEditingController()).text = entry['menu_text']?.toString() ?? '';
      }
      for (var day = 1; day <= 7; day++) {
        for (final meal in meals) { _controllers.putIfAbsent('$day:${meal['key']}', () => TextEditingController()); }
      }
      if (mounted) setState(() { _meals = meals; _loading = false; _error = null; });
    } catch (error) { if (mounted) setState(() { _loading = false; _error = error.toString().replaceFirst('Exception: ', ''); }); }
  }

  Future<void> _save() async {
    if (!(_formKey.currentState?.validate() ?? false)) return;
    setState(() => _saving = true);
    try {
      for (final meal in _meals) {
        final text = _controllers['$_day:${meal['key']}']!.text.trim();
        await Api().saveWardenMealMenu(dayOfWeek: _day, mealKey: meal['key'].toString(), menuText: text);
      }
      if (mounted) { _mobileToast(context, '${_days[_day - 1]} menu saved for residents.'); setState(() => _editing = false); }
    } catch (error) { if (mounted) _mobileToast(context, error.toString().replaceFirst('Exception: ', ''), error: true); }
    finally { if (mounted) setState(() => _saving = false); }
  }

  @override
  void dispose() { for (final controller in _controllers.values) { controller.dispose(); } super.dispose(); }

  @override
  Widget build(BuildContext context) => _WardenPage(
    title: 'Meal Timetable', hostelName: widget.hostelName,
    child: _loading ? const Center(child: CircularProgressIndicator()) : SingleChildScrollView(
      padding: const EdgeInsets.fromLTRB(16, 4, 16, 100),
      child: _GlassCard(child: _error != null ? _emptyMessage(_error!) : _meals.isEmpty ? _emptyMessage('Meals are not configured by the owner for this hostel.') : _editing ? _editor() : _table()),
    ),
  );

  Widget _table() => Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
    Text('Weekly mess timetable', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 18, fontWeight: FontWeight.w800)),
    Text('Times are defined by the owner. Select a day to edit its dishes.', style: GoogleFonts.dmSans(color: Colors.white.withOpacity(.62), fontSize: 10)),
    const SizedBox(height: 14),
    ...List.generate(7, (index) { final day = index + 1; return Container(margin: const EdgeInsets.only(bottom: 9), padding: const EdgeInsets.all(11), decoration: BoxDecoration(color: Colors.black.withOpacity(.12), borderRadius: BorderRadius.circular(14), border: Border.all(color: Colors.white.withOpacity(.08))), child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [Row(children: [Expanded(child: Text(_days[index], style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800))), TextButton.icon(onPressed: () => setState(() { _day = day; _editing = true; }), icon: const Icon(Icons.edit_rounded, size: 14), label: const Text('Edit'))]), ..._meals.map((meal) { final dish = _controllers['$day:${meal['key']}']?.text.trim() ?? ''; final time = meal['timing']?.toString().trim() ?? 'Time not set'; return Padding(padding: const EdgeInsets.only(top: 5), child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [SizedBox(width: 74, child: Text(meal['label'].toString(), style: GoogleFonts.dmSans(color: _mint, fontSize: 9, fontWeight: FontWeight.w700))), Expanded(child: Text(dish.isEmpty ? '—' : dish, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 10))), Text(time, style: GoogleFonts.dmSans(color: Colors.white.withOpacity(.55), fontSize: 8))])); })])); }),
  ]);

  Widget _editor() => Form(key: _formKey, child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
    Row(children: [IconButton(onPressed: () => setState(() => _editing = false), icon: const Icon(Icons.arrow_back_rounded, color: Colors.white)), Text('Edit daily menu', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 18, fontWeight: FontWeight.w800))]),
    Text('Timing is set by the owner and is read-only. Enter each dish separately.', style: GoogleFonts.dmSans(color: Colors.white.withOpacity(.62), fontSize: 10)), const SizedBox(height: 14),
    DropdownButtonFormField<int>(value: _day, dropdownColor: const Color(0xFF063E40), iconEnabledColor: _mint, style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w700), decoration: _inputDecoration('Select day', icon: Icons.calendar_today_outlined), items: List.generate(7, (i) => DropdownMenuItem(value: i + 1, child: Text(_days[i]))), onChanged: (value) => setState(() => _day = value ?? _day)), const SizedBox(height: 14),
    ..._meals.map((meal) { final key = '$_day:${meal['key']}'; final time = meal['timing']?.toString().trim() ?? ''; return Padding(padding: const EdgeInsets.only(bottom: 12), child: Column(children: [TextFormField(initialValue: time.isEmpty ? 'Time not set by owner' : time, readOnly: true, style: GoogleFonts.dmSans(color: _mint, fontSize: 10), decoration: _inputDecoration('${meal['label']} time', icon: Icons.schedule_rounded)), const SizedBox(height: 7), TextFormField(controller: _controllers[key], maxLength: 500, minLines: 2, maxLines: 3, autovalidateMode: AutovalidateMode.onUserInteraction, validator: (value) => (value?.trim().length ?? 0) >= 2 ? null : 'Enter the ${meal['label']} dish.', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 11), decoration: _inputDecoration('${meal['label']} dish name', icon: Icons.restaurant_menu_rounded))])); }),
    _PrimaryButton(text: _saving ? 'Saving...' : 'Save ${_days[_day - 1]} Menu', icon: Icons.save_rounded, onPressed: _saving ? null : _save),
  ]));
}

Widget _emptyMessage(String text) {
  return Padding(
    padding: const EdgeInsets.symmetric(vertical: 50),
    child: Column(
      children: [
        Icon(
          Icons.inbox_outlined,
          size: 45,
          color: Colors.white.withOpacity(0.20),
        ),
        const SizedBox(height: 10),
        Text(
          text,
          style: GoogleFonts.dmSans(
            color: Colors.white.withOpacity(0.45),
            fontSize: 10,
          ),
        ),
      ],
    ),
  );
}

String _chatInitials(String name) {
  final parts = name.trim().split(RegExp(r'\s+')).where((p) => p.isNotEmpty).toList();
  if (parts.isEmpty) return '?';
  if (parts.length == 1) return parts.first[0].toUpperCase();
  return (parts.first[0] + parts.last[0]).toUpperCase();
}
