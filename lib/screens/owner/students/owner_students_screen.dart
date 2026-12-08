import '../../../widgets/web_centered.dart';
import 'dart:convert' show utf8;
import 'dart:typed_data' show Uint8List;
import '../../../utils/save_bytes.dart';

import 'package:flutter/material.dart';
import 'package:csv/csv.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:pdf/pdf.dart';
import 'package:pdf/widgets.dart' as pw;
import 'package:printing/printing.dart';

import '../../../theme.dart';
import '../../../api.dart';
import '../../../widgets/owner_feature_frame.dart';
import '../../../widgets/responsive_shell.dart';
import 'add_student_screen.dart';
import 'student_details_screen.dart';
import '../credentials/owner_credentials_screen.dart';

class OwnerStudentsScreen extends StatefulWidget {
  final String hostelName;
  final VoidCallback? onBackToDashboard;

  const OwnerStudentsScreen({
    super.key,
    required this.hostelName,
    this.onBackToDashboard,
  });

  @override
  State<OwnerStudentsScreen> createState() => _OwnerStudentsScreenState();
}

class _OwnerStudentsScreenState extends State<OwnerStudentsScreen> {
  final TextEditingController _searchCtrl = TextEditingController();

  // Residents (confirmed stays) are what owners manage day to day, so they are
  // shown first. Booking enquiries and past/cancelled stays are kept apart.
  String _selectedFilter = 'Residents';
  String _selectedRoomFilter = 'All Rooms';

  final List<String> _filters = ['Residents', 'Awaiting room', 'Enquiries', 'Past', 'All'];

  List<Map<String, dynamic>> _students = [];
  bool _isLoadingStudents = true;
  String? _studentsError;
  @override
  void initState() {
    super.initState();
    _loadStudents();
  }

  /// Free beds per hostel; Approve is disabled when a hostel has none.
  Map<int, int> _freeBeds = {};

  Future<void> _loadFreeBeds() async {
    try {
      final data = await Api().getJson('/api/owner/free-beds');
      final rows = Api().listOf(data, 'hostels');
      if (!mounted) return;
      setState(() => _freeBeds = {
            for (final r in rows) int.tryParse('${r['hostel_id']}') ?? 0: int.tryParse('${r['free_beds']}') ?? 0,
          });
    } catch (_) {}
  }

  bool _hasFreeBed(Map<String, dynamic> student) {
    final hostelId = int.tryParse('${student['hostelId']}');
    if (hostelId == null || !_freeBeds.containsKey(hostelId)) return true;
    return (_freeBeds[hostelId] ?? 0) > 0;
  }

  Future<void> _rejectRequest(Map<String, dynamic> student) async {
    final bookingId = int.tryParse('${student['bookingId']}');
    if (bookingId == null) return;
    final ok = await showDialog<bool>(
      context: context,
      useRootNavigator: false,
      builder: (d) => AlertDialog(
        title: const Text('Reject this request?'),
        content: Text('${student['name']}\'s request and the details and documents they sent will be deleted. They will be told their booking was cancelled because no room is available.'),
        actions: [
          TextButton(onPressed: () => Navigator.pop(d, false), child: const Text('Cancel')),
          ElevatedButton(
            onPressed: () => Navigator.pop(d, true),
            style: ElevatedButton.styleFrom(backgroundColor: Colors.red.shade700, foregroundColor: Colors.white),
            child: const Text('Reject & delete'),
          ),
        ],
      ),
    );
    if (ok != true || !mounted) return;
    try {
      await Api().updateOwnerBooking(bookingId, 'rejected');
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Request rejected and the student\'s details deleted. The student has been notified.')));
      await _loadStudents();
      await _loadFreeBeds();
    } catch (error) {
      if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))));
    }
  }

  Future<void> _loadStudents() async {
    _loadFreeBeds();
    try {
      final result = await Api().getOwnerStudents();

      if (!mounted) return;

      setState(() {
        _students = result.whereType<Map>().map((item) {
          final data = Map<String, dynamic>.from(item);
          final rawPersonalEmail = data['personal_email']?.toString() ?? '';
          final personalEmail = rawPersonalEmail.toLowerCase().endsWith('@staybuddy.local')
              ? ''
              : rawPersonalEmail;

          return {
            'id': data['id'],
            'bookingId': data['booking_id'],
            'bookingStatus': data['booking_status']?.toString() ?? '',
            'hostelId': data['hostel_id'],
            'credentialIssued': data['hostel_credential_id'] != null,
            'name': data['name']?.toString() ?? 'Student',
            'email': personalEmail,
            'loginUsername': data['email']?.toString() ?? '',
            'phone': data['phone']?.toString() ?? '',
            'cnic': data['student_cnic']?.toString() ?? '',
            'university': data['university']?.toString() ?? '',
            'department': data['department']?.toString() ?? '',
            'semester': data['semester']?.toString() ?? '',
            'guardian': _primaryGuardian(data)['name']?.toString() ?? data['parent_name']?.toString() ?? '',
            'parentPhone': _primaryGuardian(data)['phone']?.toString() ?? data['parent_phone']?.toString() ?? '',
            'parentRelation': _primaryGuardian(data)['relation']?.toString() ?? data['parent_relation']?.toString() ?? '',
            'parentEmail': _primaryGuardian(data)['email']?.toString() ?? data['parent_email']?.toString() ?? '',
            'parentCity': data['parent_city']?.toString() ?? '',
            'secondaryGuardian': data['secondary_guardian_name']?.toString() ?? '',
            'secondaryRelation': data['secondary_guardian_relation']?.toString() ?? '',
            'secondaryPhone': data['secondary_guardian_phone']?.toString() ?? '',
            'secondaryEmail': data['secondary_guardian_email']?.toString() ?? '',
            'guardians': data['guardians'] is List ? List<dynamic>.from(data['guardians']) : <dynamic>[],
            'requirements': data['special_requirements']?.toString() ?? '',

            'room': data['room_number']?.toString().trim().isNotEmpty == true
                ? data['room_number'].toString()
                : 'Unassigned',
            'floor': data['floor_label']?.toString().trim().isNotEmpty == true
                ? data['floor_label'].toString()
                : '-',

            'bed': data['bed_number']?.toString().trim().isNotEmpty == true
                ? data['bed_number'].toString()
                : '-',
            'status': switch (data['booking_status']?.toString().toLowerCase()) {
              'confirmed' => 'Active',
              'pending' => 'Enquiry',
              _ => 'Past',
            },
            'admissionDate': data['admission_date']?.toString() ?? '',
            'plannedJoiningDate': data['planned_joining_date']?.toString() ?? '',
            'parentLinked': (int.tryParse('${data['linked_parents'] ?? 0}') ?? 0) > 0,
            'city': data['student_city']?.toString().trim().isNotEmpty == true
                ? data['student_city'].toString()
                : data['parent_city']?.toString() ?? '',
            'joinDate': '',
          };
        }).toList();

        _isLoadingStudents = false;
        _studentsError = null;
      });
    } catch (e) {
      if (!mounted) return;

      setState(() {
        _isLoadingStudents = false;
        _studentsError = e.toString();
      });
    }
  }

  @override
  void dispose() {
    _searchCtrl.dispose();
    super.dispose();
  }

  List<Map<String, dynamic>> get _filteredStudents {
    final query = _searchCtrl.text.trim().toLowerCase();

    return _students.where((student) {
      final name = student['name'].toString().toLowerCase();
      final email = student['email'].toString().toLowerCase();
      final room = student['room'].toString();

      final matchesSearch =
          query.isEmpty ||
          name.contains(query) ||
          email.contains(query) ||
          room.toLowerCase().contains(query);

      bool matchesFilter = true;

      if (_selectedFilter == 'Residents') {
        matchesFilter = student['status'] == 'Active';
      } else if (_selectedFilter == 'Awaiting room') {
        matchesFilter = student['status'] == 'Active' && student['room'] == 'Unassigned';
      } else if (_selectedFilter == 'Enquiries') {
        matchesFilter = student['status'] == 'Enquiry';
      } else if (_selectedFilter == 'Past') {
        matchesFilter = student['status'] == 'Past';
      }

      final matchesRoom =
          _selectedRoomFilter == 'All Rooms' ||
          student['room'] == _selectedRoomFilter;

      return matchesSearch && matchesFilter && matchesRoom;
    }).toList();
  }

  int get _activeStudents =>
      _students.where((s) => s['status'] == 'Active').length;

  int get _assignedStudents => _students
      .where((s) => s['status'] == 'Active' && s['room'] != 'Unassigned')
      .length;

  int get _enquiryStudents =>
      _students.where((s) => s['status'] == 'Enquiry').length;

  Map<String, dynamic> _primaryGuardian(Map<String, dynamic> data) {
    final raw = data['guardians'];
    if (raw is List) {
      for (final item in raw) {
        if (item is Map && item['is_primary'] == true) return Map<String, dynamic>.from(item);
      }
      if (raw.isNotEmpty && raw.first is Map) return Map<String, dynamic>.from(raw.first as Map);
    }
    return <String, dynamic>{};
  }

  int get _unassignedStudents => _students
      .where((s) => s['status'] == 'Active' && s['room'] == 'Unassigned')
      .length;

  @override
  Widget build(BuildContext context) {
    if (_isLoadingStudents) {
      return const ResponsiveShell(
        child: Scaffold(
          backgroundColor: Colors.transparent,
          body: OwnerFeatureFrame(
            child: Center(
              child: CircularProgressIndicator(color: AppTheme.tealMint),
            ),
          ),
        ),
      );
    }

    if (_studentsError != null) {
      return ResponsiveShell(
        child: Scaffold(
          backgroundColor: Colors.transparent,
          body: OwnerFeatureFrame(
            child: Center(
              child: Padding(
                padding: const EdgeInsets.all(24),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    const Icon(
                      Icons.error_outline_rounded,
                      size: 42,
                      color: AppTheme.tealMint,
                    ),
                    const SizedBox(height: 12),
                    const Text(
                      'Could not load students',
                      style: TextStyle(color: Colors.white),
                    ),
                    const SizedBox(height: 12),
                    ElevatedButton(
                      onPressed: _loadStudents,
                      child: const Text('Retry'),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      );
    }
    return ResponsiveShell(
      child: Scaffold(
        backgroundColor: Colors.transparent,
        floatingActionButtonLocation: webColumnFabLocation(context),
        floatingActionButton: _buildFab(),
        body: OwnerFeatureFrame(
          child: CustomScrollView(
            physics: const BouncingScrollPhysics(),
            slivers: [
              SliverToBoxAdapter(child: _buildHeader()),
              SliverPadding(
                padding: const EdgeInsets.fromLTRB(18, 18, 18, 0),
                sliver: SliverToBoxAdapter(child: _buildSummary()),
              ),
              SliverPadding(
                padding: const EdgeInsets.fromLTRB(18, 22, 18, 0),
                sliver: SliverToBoxAdapter(child: _buildSearchBar()),
              ),
              SliverPadding(
                padding: const EdgeInsets.fromLTRB(18, 14, 18, 0),
                sliver: SliverToBoxAdapter(child: _buildFilters()),
              ),
              SliverPadding(
                padding: const EdgeInsets.fromLTRB(18, 14, 18, 0),
                sliver: SliverToBoxAdapter(child: _buildRoomFilter()),
              ),
              SliverPadding(
                padding: const EdgeInsets.fromLTRB(18, 24, 18, 10),
                sliver: SliverToBoxAdapter(child: _buildSectionHeader()),
              ),
              _buildStudentsSliver(),
              const SliverToBoxAdapter(child: SizedBox(height: 110)),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildHeader() {
    return Container(
      decoration: const BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [Color(0xFF073F42), Color(0xFF0A696D), Color(0xFF0A797B)],
        ),
        borderRadius: BorderRadius.vertical(bottom: Radius.circular(32)),
      ),
      child: SafeArea(
        bottom: false,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(18, 14, 18, 24),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  _circleButton(
                    icon: Icons.arrow_back_rounded,
                    onTap: _goBackToDashboard,
                  ),
                  const Spacer(),
                  _circleButton(
                    icon: Icons.more_horiz_rounded,
                    onTap: _showMoreMenu,
                  ),
                ],
              ),
              const SizedBox(height: 22),
              Text(
                'Students',
                style: GoogleFonts.dmSans(
                  fontSize: 28,
                  fontWeight: FontWeight.w700,
                  color: Colors.white,
                ),
              ),
              const SizedBox(height: 5),
              Text(
                widget.hostelName,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: GoogleFonts.dmSans(
                  fontSize: 13,
                  color: Colors.white.withOpacity(0.65),
                ),
              ),
            ],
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
        customBorder: const CircleBorder(),
        child: Container(
          width: 42,
          height: 42,
          decoration: BoxDecoration(
            color: Colors.white.withOpacity(0.13),
            shape: BoxShape.circle,
            border: Border.all(color: Colors.white.withOpacity(0.18)),
          ),
          child: Icon(icon, color: Colors.white, size: 20),
        ),
      ),
    );
  }

  void _goBackToDashboard() {
    if (widget.onBackToDashboard != null) {
      widget.onBackToDashboard!();
      return;
    }
    Navigator.of(context).maybePop();
  }

  Widget _buildSummary() {
    return Container(
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: OwnerFeaturePalette.surface,
        borderRadius: BorderRadius.circular(22),
        border: Border.all(color: OwnerFeaturePalette.border, width: 0.6),
        boxShadow: [
          BoxShadow(
            color: Colors.black.withOpacity(0.035),
            blurRadius: 16,
            offset: const Offset(0, 7),
          ),
        ],
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            'Student Overview',
            style: GoogleFonts.dmSans(
              fontSize: 14,
              fontWeight: FontWeight.w700,
              color: Colors.white,
            ),
          ),
          const SizedBox(height: 16),
          Row(
            children: [
              Expanded(
                child: _summaryItem(
                  value: '$_activeStudents',
                  label: 'Residents',
                  icon: Icons.groups_rounded,
                  color: AppTheme.teal,
                ),
              ),
              _summaryDivider(),
              Expanded(
                child: _summaryItem(
                  value: '$_assignedStudents',
                  label: 'With room',
                  icon: Icons.home_work_outlined,
                  color: const Color(0xFF3478B7),
                ),
              ),
              _summaryDivider(),
              Expanded(
                child: _summaryItem(
                  value: '$_unassignedStudents',
                  label: 'Awaiting room',
                  icon: Icons.bed_outlined,
                  color: const Color(0xFF7D55B4),
                ),
              ),
              _summaryDivider(),
              Expanded(
                child: _summaryItem(
                  value: '$_enquiryStudents',
                  label: 'Enquiries',
                  icon: Icons.mark_email_unread_outlined,
                  color: const Color(0xFFB7791F),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _summaryItem({
    required String value,
    required String label,
    required IconData icon,
    required Color color,
  }) {
    return Column(
      children: [
        Icon(icon, size: 18, color: color),
        const SizedBox(height: 6),
        Text(
          value,
          style: GoogleFonts.dmSans(
            fontSize: 18,
            fontWeight: FontWeight.w700,
            color: OwnerFeaturePalette.text,
          ),
        ),
        const SizedBox(height: 2),
        Text(
          label,
          textAlign: TextAlign.center,
          style: GoogleFonts.dmSans(
            fontSize: 10,
            color: OwnerFeaturePalette.textMuted,
          ),
        ),
      ],
    );
  }

  Widget _summaryDivider() {
    return Container(width: 1, height: 42, color: OwnerFeaturePalette.border);
  }

  Widget _buildSearchBar() {
    return Container(
      decoration: BoxDecoration(
        color: OwnerFeaturePalette.surface,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: OwnerFeaturePalette.border, width: 0.7),
      ),
      child: TextField(
        controller: _searchCtrl,
        onChanged: (_) => setState(() {}),
        style: GoogleFonts.dmSans(
          fontSize: 14,
          color: const Color(0xFF163E40),
        ),
        decoration: InputDecoration(
          hintText: 'Search student, email or room...',
          hintStyle: GoogleFonts.dmSans(
            color: const Color(0xFF527275),
            fontSize: 13,
          ),
          prefixIcon: Icon(
            Icons.search_rounded,
            color: const Color(0xFF2C7779),
            size: 20,
          ),
          suffixIcon: _searchCtrl.text.isEmpty
              ? null
              : IconButton(
                  icon: const Icon(Icons.close_rounded, size: 18),
                  onPressed: () {
                    _searchCtrl.clear();
                    setState(() {});
                  },
                ),
          border: InputBorder.none,
          contentPadding: const EdgeInsets.symmetric(vertical: 15),
        ),
      ),
    );
  }

  Widget _buildFilters() {
    return SizedBox(
      height: 38,
      child: ListView.separated(
        scrollDirection: Axis.horizontal,
        itemCount: _filters.length,
        separatorBuilder: (_, __) => const SizedBox(width: 8),
        itemBuilder: (context, index) {
          final filter = _filters[index];
          final selected = filter == _selectedFilter;

          return GestureDetector(
            onTap: () {
              setState(() {
                _selectedFilter = filter;
              });
            },
            child: AnimatedContainer(
              duration: const Duration(milliseconds: 180),
              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
              decoration: BoxDecoration(
                color: selected ? AppTheme.teal : OwnerFeaturePalette.surface,
                borderRadius: BorderRadius.circular(20),
                border: Border.all(
                  color: selected ? AppTheme.teal : OwnerFeaturePalette.border,
                ),
              ),
              child: Text(
                filter,
                style: GoogleFonts.dmSans(
                  fontSize: 11,
                  fontWeight: FontWeight.w600,
                  color: selected
                      ? Colors.white
                      : OwnerFeaturePalette.textMuted,
                ),
              ),
            ),
          );
        },
      ),
    );
  }

  Widget _buildRoomFilter() {
    return Row(
      children: [
        Icon(
          Icons.meeting_room_outlined,
          size: 18,
          color: OwnerFeaturePalette.textMuted,
        ),
        const SizedBox(width: 8),
        Text(
          'Room:',
          style: GoogleFonts.dmSans(
            fontSize: 12,
            color: OwnerFeaturePalette.textMuted,
          ),
        ),
        const SizedBox(width: 10),
        Expanded(
          child: DropdownButtonHideUnderline(
            child: DropdownButton<String>(
              value: _selectedRoomFilter,
              isExpanded: true,
              borderRadius: BorderRadius.circular(16),
              dropdownColor: OwnerFeaturePalette.surfaceStrong,
              iconEnabledColor: AppTheme.tealMint,
              style: GoogleFonts.dmSans(
                fontSize: 13,
                color: Colors.white,
              ),
              items: <String>['All Rooms', ..._students.map((student) => student['room'].toString()).where((room) => room != 'Unassigned').toSet()].map((room) {
                return DropdownMenuItem(
                  value: room,
                  child: Text(
                    room,
                    style: GoogleFonts.dmSans(
                      fontSize: 13,
                      color: Colors.white,
                    ),
                  ),
                );
              }).toList(),
              onChanged: (value) {
                if (value == null) return;

                setState(() {
                  _selectedRoomFilter = value;
                });
              },
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildSectionHeader() {
    return Row(
      children: [
        Expanded(
          child: Text(
            'All Students',
            style: GoogleFonts.dmSans(
              fontSize: 20,
              fontWeight: FontWeight.w700,
              color: OwnerFeaturePalette.text,
            ),
          ),
        ),
        Text(
          '${_filteredStudents.length} found',
          style: GoogleFonts.dmSans(fontSize: 11, color: Colors.white70),
        ),
      ],
    );
  }

  Widget _buildStudentsSliver() {
    final students = _filteredStudents;

    if (students.isEmpty) {
      return SliverPadding(
        padding: const EdgeInsets.fromLTRB(18, 16, 18, 0),
        sliver: SliverToBoxAdapter(child: _buildEmptyState()),
      );
    }

    return SliverPadding(
      padding: const EdgeInsets.symmetric(horizontal: 18),
      sliver: SliverList(
        delegate: SliverChildBuilderDelegate((context, index) {
          final student = students[index];

          return Padding(
            padding: const EdgeInsets.only(bottom: 12),
            child: _buildStudentCard(student),
          );
        }, childCount: students.length),
      ),
    );
  }

  Widget _buildStudentCard(Map<String, dynamic> student) {
    final active = student['status'] == 'Active';

    return Material(
      color: Colors.transparent,
      child: InkWell(
        onTap: () => _openStudentDetails(student),
        borderRadius: BorderRadius.circular(20),
        child: Container(
          padding: const EdgeInsets.all(15),
          decoration: BoxDecoration(
            color: OwnerFeaturePalette.surface,
            borderRadius: BorderRadius.circular(20),
            border: Border.all(color: OwnerFeaturePalette.border, width: 0.6),
          ),
          child: Column(
            children: [
              Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  _studentAvatar(student['name']),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          children: [
                            Flexible(
                              child: Text(
                                student['name'],
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: GoogleFonts.dmSans(
                                  fontSize: 14,
                                  fontWeight: FontWeight.w700,
                                  color: OwnerFeaturePalette.text,
                                ),
                              ),
                            ),
                            const SizedBox(width: 8),
                            _statusChip(
                              active
                                  ? 'Resident'
                                  : student['status'] == 'Enquiry'
                                  ? 'Enquiry'
                                  : 'Past',
                              active
                                  ? const Color(0xFF3D7B53)
                                  : student['status'] == 'Enquiry'
                                  ? const Color(0xFFB7791F)
                                  : const Color(0xFF8B8B8B),
                            ),
                          ],
                        ),
                        const SizedBox(height: 4),
                        Text(
                          (student['email']?.toString().trim().isNotEmpty ?? false)
                              ? student['email'].toString()
                              : 'Personal email not provided',
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: GoogleFonts.dmSans(
                            fontSize: 11,
                            color: OwnerFeaturePalette.textMuted,
                          ),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(width: 6),
                  const Icon(
                    Icons.chevron_right_rounded,
                    color: OwnerFeaturePalette.textMuted,
                  ),
                ],
              ),
              const SizedBox(height: 15),
              Row(
                children: [
                  Expanded(
                    child: _infoMini(
                      icon: Icons.layers_outlined,
                      label: 'Floor',
                      value: student['floor'],
                      color: AppTheme.tealMint,
                    ),
                  ),
                  Expanded(
                    child: _infoMini(
                      icon: Icons.bed_rounded,
                      label: 'Room',
                      value: student['room'],
                      color: const Color(0xFF3478B7),
                    ),
                  ),
                  Expanded(
                    child: _infoMini(
                      icon: Icons.airline_seat_individual_suite_rounded,
                      label: 'Bed',
                      value: student['bed'],
                      color: const Color(0xFF7D55B4),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 14),
              if (student['bookingStatus'] == 'pending') ...[
                if (!_hasFreeBed(student))
                  Padding(
                    padding: const EdgeInsets.only(bottom: 8),
                    child: Text('No free bed in this hostel — you can only reject this request.',
                        style: GoogleFonts.dmSans(fontSize: 11, fontWeight: FontWeight.w700, color: Colors.red.shade700)),
                  ),
                Row(children: [
                  Expanded(
                    child: OutlinedButton.icon(
                      onPressed: () => _rejectRequest(student),
                      icon: const Icon(Icons.close_rounded, size: 18),
                      label: const Text('Reject'),
                      style: OutlinedButton.styleFrom(
                        foregroundColor: Colors.red.shade700,
                        side: BorderSide(color: Colors.red.shade300),
                        padding: const EdgeInsets.symmetric(vertical: 12),
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(13)),
                      ),
                    ),
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    flex: 2,
                    child: ElevatedButton.icon(
                      onPressed: _hasFreeBed(student) ? () => _issueHostelCredential(student) : null,
                      icon: const Icon(Icons.key_rounded, size: 18),
                      label: Text(student['credentialIssued'] == true ? 'Send new password' : 'Approve & send password'),
                      style: ElevatedButton.styleFrom(
                        backgroundColor: AppTheme.teal,
                        foregroundColor: Colors.white,
                        elevation: 0,
                        padding: const EdgeInsets.symmetric(vertical: 12),
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(13)),
                      ),
                    ),
                  ),
                ]),
                const SizedBox(height: 14),
              ],
              Container(
                padding: const EdgeInsets.symmetric(
                  horizontal: 12,
                  vertical: 10,
                ),
                decoration: BoxDecoration(
                  color: OwnerFeaturePalette.surfaceSoft,
                  borderRadius: BorderRadius.circular(14),
                ),
                child: Row(
                  children: [
                    Icon(
                      student['parentLinked']
                          ? Icons.family_restroom_rounded
                          : Icons.link_off_rounded,
                      size: 17,
                      color: student['parentLinked']
                          ? AppTheme.teal
                          : OwnerFeaturePalette.textMuted,
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        student['parentLinked']
                            ? 'Parent account linked'
                            : 'Parent account not linked',
                        style: GoogleFonts.dmSans(
                          fontSize: 11,
                          color: student['parentLinked']
                              ? AppTheme.teal
                              : OwnerFeaturePalette.textMuted,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _studentAvatar(String name) {
    final parts = name.trim().split(' ');

    String initials = parts.isEmpty
        ? 'S'
        : parts.first.characters.first.toUpperCase();

    if (parts.length > 1) {
      initials += parts.last.characters.first.toUpperCase();
    }

    return Container(
      width: 50,
      height: 50,
      decoration: BoxDecoration(
        gradient: LinearGradient(
          colors: [
            AppTheme.teal.withOpacity(0.18),
            AppTheme.tealMint.withOpacity(0.28),
          ],
        ),
        shape: BoxShape.circle,
      ),
      child: Center(
        child: Text(
          initials,
          style: GoogleFonts.dmSans(
            fontSize: 16,
            fontWeight: FontWeight.w800,
            color: AppTheme.teal,
          ),
        ),
      ),
    );
  }

  Widget _infoMini({
    required IconData icon,
    required String label,
    required String value,
    required Color color,
  }) {
    return Column(
      children: [
        Icon(icon, size: 16, color: color),
        const SizedBox(height: 4),
        Text(
          value,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          textAlign: TextAlign.center,
          style: GoogleFonts.dmSans(
            fontSize: 11,
            fontWeight: FontWeight.w700,
            color: OwnerFeaturePalette.text,
          ),
        ),
        const SizedBox(height: 2),
        Text(
          label,
          style: GoogleFonts.dmSans(
            fontSize: 9,
            color: OwnerFeaturePalette.textMuted,
          ),
        ),
      ],
    );
  }

  Widget _statusChip(String text, Color color) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
      decoration: BoxDecoration(
        color: color.withOpacity(0.10),
        borderRadius: BorderRadius.circular(20),
      ),
      child: Text(
        text,
        style: GoogleFonts.dmSans(
          fontSize: 9,
          fontWeight: FontWeight.w700,
          color: color,
        ),
      ),
    );
  }

  Widget _buildEmptyState() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 42),
      decoration: BoxDecoration(
        color: OwnerFeaturePalette.surface,
        borderRadius: BorderRadius.circular(22),
        border: Border.all(color: OwnerFeaturePalette.border),
      ),
      child: Column(
        children: [
          Container(
            width: 70,
            height: 70,
            decoration: BoxDecoration(
              color: AppTheme.teal.withOpacity(0.07),
              shape: BoxShape.circle,
            ),
            child: Icon(Icons.groups_outlined, size: 31, color: AppTheme.teal),
          ),
          const SizedBox(height: 16),
          Text(
            'No students found',
            style: GoogleFonts.dmSans(
              fontSize: 20,
              fontWeight: FontWeight.w700,
              color: OwnerFeaturePalette.text,
            ),
          ),
          const SizedBox(height: 6),
          Text(
            'Try changing the filters or add a new student.',
            textAlign: TextAlign.center,
            style: GoogleFonts.dmSans(
              fontSize: 12,
              height: 1.5,
              color: OwnerFeaturePalette.textMuted,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildFab() {
    return FloatingActionButton.extended(
      backgroundColor: AppTheme.teal,
      foregroundColor: Colors.white,
      elevation: 3,
      icon: const Icon(Icons.person_add_alt_1_rounded),
      label: Text(
        'Add Student',
        style: GoogleFonts.dmSans(fontSize: 12, fontWeight: FontWeight.w700),
      ),
      onPressed: _openAddStudent,
    );
  }

  Future<void> _issueHostelCredential(Map<String, dynamic> student) async {
    final bookingId = int.tryParse('${student['bookingId']}');
    if (bookingId == null) return;
    try {
      final result = await Api().issueOwnerHostelCredential(bookingId);
      if (!mounted) return;
      final password = result['temporary_password']?.toString() ?? '';
      await showDialog<void>(
        context: context,
        // Show inside ResponsiveShell's Navigator rather than the desktop-wide
        // root overlay.
        useRootNavigator: false,
        builder: (context) => AlertDialog(
          title: const Text('Booking approved'),
          content: SelectableText(
            result['email_sent'] == true
                ? 'The hostel password was emailed to ${student['name']}.\n\nThey tap Password on this booking in My Bookings to open your hostel\'s student portal and choose their room.\n\nPassword (for your records): $password'
                : 'The email could not be sent, so please give ${student['name']} this hostel password yourself:\n\n$password\n\nThey tap Password on this booking in My Bookings to open your hostel\'s student portal and choose their room.',
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(context),
              child: const Text('Done'),
            ),
          ],
        ),
      );
    } catch (error) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))),
      );
    }
  }

  Future<void> _openStudentDetails(Map<String, dynamic> student) async {
    await Navigator.push(
      context,
      MaterialPageRoute(
        builder: (_) => StudentDetailsScreen(
          student: student,
          hostelName: widget.hostelName,
        ),
      ),
    );
    if (mounted) _loadStudents();
  }

  void _openAddStudent() async {
    final result = await Navigator.push<Map<String, dynamic>>(
      context,
      MaterialPageRoute(
        builder: (_) => AddStudentScreen(hostelName: widget.hostelName),
      ),
    );

    if (result == null) return;

    setState(() {
      _students.insert(0, result);
    });

    if (!mounted) return;

    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(
        SnackBar(
          behavior: SnackBarBehavior.floating,
          backgroundColor: const Color(0xFF285F46),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(15),
          ),
          content: Row(
            children: [
              const Icon(
                Icons.check_circle_rounded,
                color: Colors.white,
                size: 18,
              ),
              const SizedBox(width: 9),
              Expanded(
                child: Text(
                  '${result['name']} added successfully',
                  style: GoogleFonts.dmSans(color: Colors.white),
                ),
              ),
            ],
          ),
        ),
      );
  }

  void _showMoreMenu() {
    showModalBottomSheet(
      context: context,
      backgroundColor: Colors.transparent,
      builder: (_) {
        return SafeArea(
          top: false,
          child: Container(
            margin: const EdgeInsets.all(12),
            padding: const EdgeInsets.all(18),
            decoration: BoxDecoration(
              color: OwnerFeaturePalette.surfaceStrong,
              borderRadius: BorderRadius.circular(26),
            ),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                _menuTile(
                  icon: Icons.download_outlined,
                  title: 'Export student list',
                  subtitle: 'Download PDF or Excel-compatible CSV',
                  onTap: () {
                    Navigator.pop(context);
                    _showExportOptions();
                  },
                ),
                _menuTile(
                  icon: Icons.password_rounded,
                  title: 'Manage credentials',
                  subtitle: 'Student login accounts',
                  onTap: () {
                    Navigator.pop(context);
                    Navigator.push(context, MaterialPageRoute(builder: (_) => OwnerCredentialsScreen(hostelName: widget.hostelName)));
                  },
                ),
              ],
            ),
          ),
        );
      },
    );
  }

  void _showExportOptions() {
    showModalBottomSheet<void>(
      context: context,
      backgroundColor: OwnerFeaturePalette.surfaceStrong,
      builder: (sheetContext) => SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(20),
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            Text('Export student list', style: GoogleFonts.dmSans(fontSize: 24, fontWeight: FontWeight.w700, color: Colors.white)),
            const SizedBox(height: 8),
            Text('Includes the currently saved student, room, bed and contact records.', style: GoogleFonts.dmSans(fontSize: 11, color: Colors.white70)),
            const SizedBox(height: 16),
            ListTile(
              leading: const Icon(Icons.picture_as_pdf_outlined, color: AppTheme.tealMint),
              title: const Text('Export PDF', style: TextStyle(color: Colors.white)),
              onTap: () { Navigator.pop(sheetContext); _exportPdf(); },
            ),
            ListTile(
              leading: const Icon(Icons.table_view_outlined, color: AppTheme.tealMint),
              title: const Text('Export Excel (.csv)', style: TextStyle(color: Colors.white)),
              subtitle: const Text('Opens directly in Microsoft Excel', style: TextStyle(color: Colors.white70, fontSize: 11)),
              onTap: () { Navigator.pop(sheetContext); _exportCsv(); },
            ),
          ]),
        ),
      ),
    );
  }

  Future<void> _exportPdf() async {
    final report = pw.Document();
    pw.Widget detail(String label, Object? value) {
      final text = value?.toString().trim() ?? '';
      return pw.Container(
        width: 178,
        padding: const pw.EdgeInsets.only(bottom: 8),
        child: pw.Column(
          crossAxisAlignment: pw.CrossAxisAlignment.start,
          children: [
            pw.Text(label, style: const pw.TextStyle(fontSize: 7, color: PdfColors.grey700)),
            pw.SizedBox(height: 2),
            pw.Text(text.isEmpty ? 'Not provided' : text, style: const pw.TextStyle(fontSize: 8)),
          ],
        ),
      );
    }

    report.addPage(pw.MultiPage(
      pageFormat: PdfPageFormat.a4.landscape,
      build: (_) => [
        pw.Text('${widget.hostelName} — Complete Student List', style: pw.TextStyle(fontSize: 20, fontWeight: pw.FontWeight.bold)),
        pw.SizedBox(height: 6),
        pw.Text('Generated ${DateTime.now().toLocal()}', style: const pw.TextStyle(fontSize: 7, color: PdfColors.grey700)),
        pw.SizedBox(height: 12),
        ..._students.map((student) => pw.Container(
          margin: const pw.EdgeInsets.only(bottom: 10),
          padding: const pw.EdgeInsets.all(12),
          decoration: pw.BoxDecoration(border: pw.Border.all(color: PdfColors.grey400), borderRadius: pw.BorderRadius.circular(6)),
          child: pw.Column(crossAxisAlignment: pw.CrossAxisAlignment.start, children: [
            pw.Text(student['name']?.toString() ?? 'Student', style: pw.TextStyle(fontSize: 13, fontWeight: pw.FontWeight.bold)),
            pw.SizedBox(height: 8),
            pw.Wrap(spacing: 12, runSpacing: 2, children: [
              detail('Personal email', student['email']), detail('StayBuddy login', student['loginUsername']),
              detail('Phone', student['phone']), detail('CNIC / B-Form', student['cnic']),
              detail('Floor', student['floor']), detail('Room', student['room']), detail('Bed', student['bed']),
              detail('University / school / workplace', student['university']), detail('Department / role', student['department']),
              detail('Semester / year', student['semester']), detail('Guardian', student['guardian']),
              detail('Guardian relationship', student['parentRelation']), detail('Guardian phone', student['parentPhone']),
              detail('Guardian email', student['parentEmail']), detail('Guardian city', student['city']),
              detail('Admission date', student['admissionDate']), detail('Planned joining date', student['plannedJoiningDate']),
            ]),
          ]),
        )),
      ],
    ));
    await Printing.sharePdf(bytes: await report.save(), filename: 'staybuddy-students.pdf');
  }

  Future<void> _exportCsv() async {
    final csv = const ListToCsvConverter().convert([
      ['Name', 'Personal Email', 'StayBuddy Login', 'Phone', 'CNIC / B-Form', 'Floor', 'Room', 'Bed', 'University / School / Workplace', 'Department / Role', 'Guardian', 'Guardian Relation', 'Guardian Phone', 'Guardian Email', 'City', 'Admission Date', 'Planned Joining Date'],
      ..._students.map((student) => [
        student['name'] ?? '', student['email'] ?? '', student['loginUsername'] ?? '', student['phone'] ?? '',
        student['cnic'] ?? '', student['floor'] ?? '', student['room'] ?? '', student['bed'] ?? '',
        student['university'] ?? '', student['department'] ?? '', student['guardian'] ?? '', student['parentRelation'] ?? '', student['parentPhone'] ?? '', student['parentEmail'] ?? '', student['city'] ?? '', student['admissionDate'] ?? '', student['plannedJoiningDate'] ?? '',
      ]),
    ]);
    await saveBytes(Uint8List.fromList(utf8.encode(csv)), 'staybuddy-students.csv', 'text/csv;charset=utf-8');
    _temporaryMessage('Excel-compatible student list downloaded.');
  }

  Widget _menuTile({
    required IconData icon,
    required String title,
    required String subtitle,
    required VoidCallback onTap,
  }) {
    return ListTile(
      onTap: onTap,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
      leading: Container(
        width: 42,
        height: 42,
        decoration: BoxDecoration(
          color: AppTheme.teal.withOpacity(0.08),
          borderRadius: BorderRadius.circular(12),
        ),
        child: Icon(icon, size: 20, color: AppTheme.teal),
      ),
      title: Text(
        title,
        style: GoogleFonts.dmSans(
          fontSize: 13,
          fontWeight: FontWeight.w600,
          color: OwnerFeaturePalette.text,
        ),
      ),
      subtitle: Text(
        subtitle,
        style: GoogleFonts.dmSans(
          fontSize: 10,
          color: OwnerFeaturePalette.textMuted,
        ),
      ),
      trailing: const Icon(Icons.chevron_right_rounded),
    );
  }

  void _temporaryMessage(String message) {
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(
        SnackBar(
          behavior: SnackBarBehavior.floating,
          content: Text(message, style: GoogleFonts.dmSans()),
        ),
      );
  }
}
