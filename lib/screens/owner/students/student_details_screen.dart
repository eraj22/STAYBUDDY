import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../../api.dart';
import '../../../theme.dart';
import '../../../widgets/owner_feature_frame.dart';
import '../../../widgets/responsive_shell.dart';
import '../../../widgets/video_background.dart';
import '../../../widgets/cnic_upload.dart';

class StudentDetailsScreen extends StatefulWidget {
  final Map<String, dynamic> student;
  final String hostelName;

  const StudentDetailsScreen({
    super.key,
    required this.student,
    required this.hostelName,
  });

  @override
  State<StudentDetailsScreen> createState() => _StudentDetailsScreenState();
}

class _StudentDetailsScreenState extends State<StudentDetailsScreen> {
  Map<String, dynamic> get student => widget.student;
  String get hostelName => widget.hostelName;

  @override
  Widget build(BuildContext context) {
    final bool isActive = student['status'] == 'Active';
    final bool parentLinked = student['parentLinked'] == true;

    return ResponsiveShell(
      child: Scaffold(
        backgroundColor: Colors.transparent,
        body: OwnerFeatureFrame(
          child: CustomScrollView(
            physics: const BouncingScrollPhysics(),
            slivers: [
            SliverToBoxAdapter(
              child: _buildHeader(
                context,
                isActive: isActive,
              ),
            ),

            SliverPadding(
              padding: const EdgeInsets.fromLTRB(18, 18, 18, 0),
              sliver: SliverToBoxAdapter(
                child: _buildQuickInfo(
                  parentLinked: parentLinked,
                ),
              ),
            ),

            SliverPadding(
              padding: const EdgeInsets.fromLTRB(18, 24, 18, 10),
              sliver: SliverToBoxAdapter(
                child: _sectionTitle(
                  title: 'Resident Information',
                  subtitle: 'Personal and contact details',
                ),
              ),
            ),

            SliverPadding(
              padding: const EdgeInsets.symmetric(horizontal: 18),
              sliver: SliverToBoxAdapter(
                child: _buildInformationCard(),
              ),
            ),

            SliverPadding(
              padding: const EdgeInsets.fromLTRB(18, 24, 18, 10),
              sliver: SliverToBoxAdapter(
                child: _sectionTitle(
                  title: 'Accommodation',
                  subtitle: 'Current room and bed assignment',
                ),
              ),
            ),

            SliverPadding(
              padding: const EdgeInsets.symmetric(horizontal: 18),
              sliver: SliverToBoxAdapter(
                child: _buildAccommodationCard(
                  context,
                ),
              ),
            ),

            SliverPadding(
              padding: const EdgeInsets.fromLTRB(18, 24, 18, 10),
              sliver: SliverToBoxAdapter(
                child: _sectionTitle(
                  title: 'Guardian',
                  subtitle: 'Linked family information',
                ),
              ),
            ),

            SliverPadding(
              padding: const EdgeInsets.symmetric(horizontal: 18),
              sliver: SliverToBoxAdapter(
                child: _buildGuardianCard(
                  parentLinked: parentLinked,
                ),
              ),
            ),

            // 16.x: the CNIC pictures the student and parents uploaded.
            if (int.tryParse('${student['id'] ?? ''}') != null) ...[
              SliverPadding(
                padding: const EdgeInsets.fromLTRB(18, 24, 18, 10),
                sliver: SliverToBoxAdapter(
                  child: _sectionTitle(
                    title: 'CNIC Pictures',
                    subtitle: 'Uploaded by the resident and guardian',
                  ),
                ),
              ),
              SliverPadding(
                padding: const EdgeInsets.symmetric(horizontal: 18),
                sliver: SliverToBoxAdapter(
                  child: _sectionCard(children: [
                    StaffCnicDocumentsPanel(studentId: int.parse('${student['id']}'), dark: false),
                  ]),
                ),
              ),
            ],


              const SliverToBoxAdapter(child: SizedBox(height: 40)),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildHeader(
    BuildContext context, {
    required bool isActive,
  }) {
    return SafeArea(
      bottom: false,
      child: Padding(
          padding: const EdgeInsets.fromLTRB(
            18,
            14,
            18,
            26,
          ),
          child: Column(
            children: [
              Row(
                children: [
                  _circleButton(
                    icon: Icons.arrow_back_rounded,
                    onTap: () => Navigator.pop(context),
                  ),

                  const Spacer(),

                ],
              ),

              const SizedBox(height: 24),

              _buildAvatar(),

              const SizedBox(height: 14),

              Text(
                student['name']?.toString() ?? 'Resident',
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                textAlign: TextAlign.center,
                style: GoogleFonts.dmSans(
                  fontSize: 28,
                  fontWeight: FontWeight.w700,
                  color: Colors.white,
                ),
              ),

              const SizedBox(height: 6),

              Text(
                'StayBuddy login: ${student['loginUsername']?.toString() ?? ''}',
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                textAlign: TextAlign.center,
                style: GoogleFonts.dmSans(
                  fontSize: 12,
                  color: Colors.white.withOpacity(0.65),
                ),
              ),

              const SizedBox(height: 12),

              Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  _headerChip(
                    icon: isActive
                        ? Icons.verified_rounded
                        : Icons.pause_circle_rounded,
                    text: isActive ? 'Active' : 'Inactive',
                    color: isActive
                        ? AppTheme.tealMint
                        : Colors.orange.shade200,
                  ),

                  const SizedBox(width: 8),

                  _headerChip(
                    icon: Icons.apartment_rounded,
                    text: hostelName,
                    color: Colors.white,
                  ),
                ],
              ),
            ],
          ),
      ),
    );
  }

  Widget _buildAvatar() {
    final name = student['name']?.toString().trim() ?? 'S';
    final parts = name.split(' ');

    String initials =
        parts.isNotEmpty && parts.first.isNotEmpty
            ? parts.first[0].toUpperCase()
            : 'S';

    if (parts.length > 1 && parts.last.isNotEmpty) {
      initials += parts.last[0].toUpperCase();
    }

    return Stack(
      clipBehavior: Clip.none,
      children: [
        Container(
          width: 92,
          height: 92,
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            color: Colors.white.withOpacity(0.12),
            border: Border.all(
              color: Colors.white.withOpacity(0.25),
              width: 2,
            ),
          ),
          child: Center(
            child: Text(
              initials,
              style: GoogleFonts.dmSans(
                fontSize: 28,
                fontWeight: FontWeight.w800,
                color: Colors.white,
              ),
            ),
          ),
        ),

        Positioned(
          bottom: 2,
          right: 2,
          child: Container(
            width: 26,
            height: 26,
            decoration: BoxDecoration(
              color: AppTheme.tealMint,
              shape: BoxShape.circle,
              border: Border.all(
                color: const Color(0xFF0A696D),
                width: 2,
              ),
            ),
            child: const Icon(
              Icons.check_rounded,
              size: 15,
              color: Color(0xFF073F42),
            ),
          ),
        ),
      ],
    );
  }

  Widget _circleButton({
    required IconData icon,
    required VoidCallback onTap,
  }) {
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
            border: Border.all(
              color: Colors.white.withOpacity(0.18),
            ),
          ),
          child: Icon(
            icon,
            color: Colors.white,
            size: 20,
          ),
        ),
      ),
    );
  }

  Widget _headerChip({
    required IconData icon,
    required String text,
    required Color color,
  }) {
    return Container(
      constraints: const BoxConstraints(
        maxWidth: 160,
      ),
      padding: const EdgeInsets.symmetric(
        horizontal: 10,
        vertical: 6,
      ),
      decoration: BoxDecoration(
        color: Colors.white.withOpacity(0.10),
        borderRadius: BorderRadius.circular(20),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(
            icon,
            size: 13,
            color: color,
          ),
          const SizedBox(width: 5),
          Flexible(
            child: Text(
              text,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: GoogleFonts.dmSans(
                fontSize: 10,
                fontWeight: FontWeight.w600,
                color: color,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildQuickInfo({required bool parentLinked}) {
    final room = student['room']?.toString() ?? 'Unassigned';
    final bed = student['bed']?.toString() ?? '-';

    return LayoutBuilder(
      builder: (context, constraints) {
        final cardWidth =
            (constraints.maxWidth - 12) / 2;

        return Wrap(
          spacing: 12,
          runSpacing: 12,
          children: [
            SizedBox(
              width: cardWidth,
              child: _quickInfoCard(
                icon: Icons.bed_rounded,
                label: 'Room & Bed',
                value: room == 'Unassigned'
                    ? 'Unassigned'
                    : '${student['floor'] ?? '-'} · Room $room · Bed $bed',
                color: const Color(0xFF3478B7),
                background:
                    const Color(0xFFEAF3FB),
              ),
            ),


            SizedBox(
              width: cardWidth,
              child: _quickInfoCard(
                icon: Icons.family_restroom_rounded,
                label: 'Guardian',
                value: parentLinked
                    ? 'Linked'
                    : 'Not linked',
                color: parentLinked
                    ? AppTheme.teal
                    : AppTheme.textMuted,
                background: parentLinked
                    ? AppTheme.teal.withOpacity(0.07)
                    : AppTheme.bgSecondary,
              ),
            ),

            SizedBox(
              width: cardWidth,
              child: _quickInfoCard(
                icon: Icons.key_outlined,
                label: 'Account',
                value: 'Created',
                color: const Color(0xFF7D55B4),
                background: const Color(0xFFF2ECFB),
              ),
            ),
          ],
        );
      },
    );
  }

  Widget _quickInfoCard({
    required IconData icon,
    required String label,
    required String value,
    required Color color,
    required Color background,
  }) {
    return Container(
      padding: const EdgeInsets.all(15),
      decoration: BoxDecoration(
        color: AppTheme.card,
        borderRadius: BorderRadius.circular(18),
        border: Border.all(
          color: AppTheme.border,
          width: 0.6,
        ),
      ),
      child: Row(
        children: [
          Container(
            width: 42,
            height: 42,
            decoration: BoxDecoration(
              color: background,
              borderRadius: BorderRadius.circular(13),
            ),
            child: Icon(
              icon,
              color: color,
              size: 20,
            ),
          ),

          const SizedBox(width: 11),

          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  value,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.dmSans(
                    fontSize: 13,
                    fontWeight: FontWeight.w700,
                    color: AppTheme.textPrimary,
                  ),
                ),

                const SizedBox(height: 2),

                Text(
                  label,
                  style: GoogleFonts.dmSans(
                    fontSize: 10,
                    color: AppTheme.textMuted,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _sectionTitle({
    required String title,
    required String subtitle,
  }) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          title,
          style: GoogleFonts.dmSans(
            fontSize: 20,
            fontWeight: FontWeight.w700,
            color: Colors.white,
          ),
        ),
        const SizedBox(height: 2),
        Text(
          subtitle,
          style: GoogleFonts.dmSans(
            fontSize: 11,
            color: Colors.white70,
          ),
        ),
      ],
    );
  }

  Widget _buildInformationCard() {
    return _sectionCard(
      children: [
        _infoRow(
          icon: Icons.person_outline_rounded,
          label: 'Full Name',
          value: student['name']?.toString() ?? '-',
        ),
        _divider(),
        _infoRow(
          icon: Icons.badge_outlined,
          label: 'CNIC / B-Form',
          value: student['cnic']?.toString().isNotEmpty == true ? student['cnic'].toString() : '-',
        ),
        _divider(),
        _infoRow(
          icon: Icons.school_outlined,
          label: 'University / Department',
          value: [student['university'], student['department']].where((value) => value?.toString().isNotEmpty == true).join(' · ').isNotEmpty ? [student['university'], student['department']].where((value) => value?.toString().isNotEmpty == true).join(' · ') : '-',
        ),
        _divider(),
        _infoRow(
          icon: Icons.email_outlined,
          label: 'Personal email',
          value: student['email']?.toString().trim().isNotEmpty == true
              ? student['email'].toString()
              : 'Not provided',
        ),
        _divider(),
        _infoRow(
          icon: Icons.phone_outlined,
          label: 'Phone',
          value: student['phone']?.toString().trim().isNotEmpty == true ? student['phone'].toString() : 'Not provided',
        ),
        _divider(),
        _infoRow(
          icon: Icons.location_city_outlined,
          label: 'City',
          value: student['city']?.toString() ?? '-',
        ),
        if (student['admissionDate']?.toString().trim().isNotEmpty == true) ...[
          _divider(),
          _infoRow(icon: Icons.how_to_reg_outlined, label: 'Admission date', value: student['admissionDate'].toString()),
        ],
        if (student['plannedJoiningDate']?.toString().trim().isNotEmpty == true) ...[
          _divider(),
          _infoRow(icon: Icons.event_available_outlined, label: 'Planned joining date', value: student['plannedJoiningDate'].toString()),
        ],
      ],
    );
  }

  Widget _buildAccommodationCard(
    BuildContext context,
  ) {
    final room =
        student['room']?.toString() ?? 'Unassigned';
    final bed = student['bed']?.toString() ?? '-';
    final floor = student['floor']?.toString() ?? '-';
    final isAssigned = room != 'Unassigned';

    return Container(
      padding: const EdgeInsets.all(17),
      decoration: BoxDecoration(
        color: AppTheme.card,
        borderRadius: BorderRadius.circular(20),
        border: Border.all(
          color: AppTheme.border,
        ),
      ),
      child: Column(
        children: [
          Row(
            children: [
              Container(
                width: 46,
                height: 46,
                decoration: BoxDecoration(
                  color: AppTheme.teal.withOpacity(0.07),
                  borderRadius: BorderRadius.circular(14),
                ),
                child: Icon(
                  Icons.apartment_rounded,
                  color: AppTheme.teal,
                  size: 22,
                ),
              ),

              const SizedBox(width: 12),

              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      isAssigned
                          ? '$floor · Room $room'
                          : 'No room assigned',
                      style: GoogleFonts.dmSans(
                        fontSize: 14,
                        fontWeight: FontWeight.w700,
                        color: AppTheme.textPrimary,
                      ),
                    ),
                    const SizedBox(height: 3),
                    Text(
                      isAssigned
                          ? 'Bed $bed · $hostelName'
                          : 'Assign a room and bed to this resident',
                      style: GoogleFonts.dmSans(
                        fontSize: 11,
                        color: AppTheme.textMuted,
                      ),
                    ),
                  ],
                ),
              ),

              if (isAssigned)
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 9,
                    vertical: 5,
                  ),
                  decoration: BoxDecoration(
                    color:
                        const Color(0xFFEDF6EF),
                    borderRadius:
                        BorderRadius.circular(20),
                  ),
                  child: Text(
                    'Assigned',
                    style: GoogleFonts.dmSans(
                      fontSize: 9,
                      fontWeight: FontWeight.w700,
                      color:
                          const Color(0xFF3D7B53),
                    ),
                  ),
                ),
            ],
          ),

          const SizedBox(height: 17),

          SizedBox(
            width: double.infinity,
            height: 48,
            child: OutlinedButton.icon(
              onPressed: () => _showRoomAssignment(context),
              icon: Icon(
                isAssigned
                    ? Icons.swap_horiz_rounded
                    : Icons.add_home_work_outlined,
                size: 18,
              ),
              label: Text(
                isAssigned
                    ? 'Change Room / Bed'
                    : 'Assign Room / Bed',
                style: GoogleFonts.dmSans(
                  fontSize: 12,
                  fontWeight: FontWeight.w700,
                ),
              ),
              style: OutlinedButton.styleFrom(
                foregroundColor: AppTheme.teal,
                side: BorderSide(
                  color: AppTheme.teal.withOpacity(0.45),
                ),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(15),
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }

  Future<void> _showRoomAssignment(BuildContext context) async {
    final bookingId = int.tryParse(student['bookingId']?.toString() ?? '');
    if (bookingId == null) {
      _temporaryMessage(context, 'This resident booking is not available yet.');
      return;
    }
    try {
      final rooms = await Api().getAvailableRoomsForBooking(bookingId);
      if (!context.mounted) return;
      if (rooms.isEmpty) {
        _temporaryMessage(context, 'No rooms with available beds were found.');
        return;
      }
      Map<String, dynamic>? selected = Map<String, dynamic>.from(rooms.first as Map);
      String? selectedBed = _availableBeds(selected).isEmpty ? null : _availableBeds(selected).first;
      var saving = false;
      await showModalBottomSheet<void>(
        context: context,
        isScrollControlled: true,
        backgroundColor: AppTheme.bg,
        builder: (sheetContext) => StatefulBuilder(
          builder: (sheetContext, setSheetState) => SafeArea(
            child: Padding(
              padding: EdgeInsets.fromLTRB(20, 18, 20, 20 + MediaQuery.viewInsetsOf(sheetContext).bottom),
              child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text('Assign room & bed', style: GoogleFonts.dmSans(fontSize: 24, fontWeight: FontWeight.w700, color: AppTheme.textPrimary)),
                const SizedBox(height: 5),
                Text('Choose the exact room and free bed for this resident.', style: GoogleFonts.dmSans(fontSize: 11, color: AppTheme.textMuted)),
                const SizedBox(height: 18),
                DropdownButtonFormField<int>(
                  value: int.tryParse(selected?['id']?.toString() ?? ''),
                  isExpanded: true,
                  decoration: InputDecoration(labelText: 'Available room', border: OutlineInputBorder(borderRadius: BorderRadius.circular(14))),
                  items: rooms.whereType<Map>().map((raw) {
                    final room = Map<String, dynamic>.from(raw);
                    return DropdownMenuItem<int>(
                      value: int.tryParse(room['id']?.toString() ?? ''),
                      child: Text('Room ${room['room_number']} · ${room['available_capacity']} bed(s) available'),
                    );
                  }).toList(),
                  onChanged: saving ? null : (id) => setSheetState(() {
                    selected = rooms.whereType<Map>().map((item) => Map<String, dynamic>.from(item)).firstWhere((room) => room['id'].toString() == id.toString());
                    selectedBed = _availableBeds(selected).isEmpty ? null : _availableBeds(selected).first;
                  }),
                ),
                const SizedBox(height: 16),
                DropdownButtonFormField<String>(
                  value: selectedBed,
                  isExpanded: true,
                  decoration: InputDecoration(labelText: 'Available bed number', border: OutlineInputBorder(borderRadius: BorderRadius.circular(14))),
                  items: _availableBeds(selected).map((bed) => DropdownMenuItem<String>(value: bed, child: Text('Bed $bed'))).toList(),
                  onChanged: saving ? null : (bed) => setSheetState(() => selectedBed = bed),
                ),
                const SizedBox(height: 16),
                SizedBox(width: double.infinity, child: ElevatedButton.icon(
                  onPressed: saving || selected == null || selectedBed == null ? null : () async {
                    setSheetState(() => saving = true);
                    try {
                      await Api().changeBookingAllocation(bookingId: bookingId, roomId: int.parse(selected!['id'].toString()), bedNumber: selectedBed!);
                      if (sheetContext.mounted) Navigator.pop(sheetContext);
                      if (context.mounted) {
                        _temporaryMessage(context, 'Room and first available bed assigned.');
                        Navigator.pop(context, true);
                      }
                    } catch (error) {
                      if (sheetContext.mounted) setSheetState(() => saving = false);
                      _temporaryMessage(context, error.toString().replaceFirst('Exception: ', ''));
                    }
                  },
                  icon: saving ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white)) : const Icon(Icons.check_rounded),
                  label: Text(saving ? 'Assigning...' : 'Assign room & bed'),
                  style: ElevatedButton.styleFrom(backgroundColor: AppTheme.teal, foregroundColor: Colors.white, padding: const EdgeInsets.symmetric(vertical: 14)),
                )),
              ]),
            ),
          ),
        ),
      );
    } catch (error) {
      if (context.mounted) _temporaryMessage(context, error.toString().replaceFirst('Exception: ', ''));
    }
  }

  List<String> _availableBeds(Map<String, dynamic>? room) {
    final raw = room?['available_beds'];
    if (raw is List) return raw.map((bed) => bed.toString()).toList();
    return <String>[];
  }

  /// Every guardian the student gave: saved guardians first, then the
  /// guardians typed in the booking application (no duplicates).
  List<Map<String, String>> get _allGuardians {
    final out = <Map<String, String>>[];
    final seen = <String>{};
    void add(dynamic name, dynamic relation, dynamic phone, dynamic email) {
      final n = name?.toString().trim() ?? '';
      if (n.isEmpty) return;
      final key = '${n.toLowerCase()}|${phone ?? ''}';
      if (!seen.add(key)) return;
      out.add({
        'name': n,
        'relation': relation?.toString().trim() ?? '',
        'phone': phone?.toString().trim() ?? '',
        'email': email?.toString().trim() ?? '',
      });
    }
    final raw = student['guardians'];
    if (raw is List) {
      for (final g in raw.whereType<Map>()) {
        add(g['name'], g['relation'], g['phone'], g['email']);
      }
    }
    add(student['guardian'], student['parentRelation'], student['parentPhone'], student['parentEmail']);
    add(student['secondaryGuardian'], student['secondaryRelation'], student['secondaryPhone'], student['secondaryEmail']);
    return out;
  }

  Widget _buildGuardianCard({
    required bool parentLinked,
  }) {
    final guardians = _allGuardians;
    return _sectionCard(
      children: [
        if (guardians.isEmpty)
          _infoRow(
            icon: Icons.family_restroom_rounded,
            label: 'Guardian',
            value: 'Not provided',
          ),
        for (var i = 0; i < guardians.length; i++) ...[
          if (i > 0) _divider(),
          _infoRow(
            icon: Icons.family_restroom_rounded,
            label: guardians.length > 1 ? 'Guardian ${i + 1}' : 'Guardian',
            value: [
              guardians[i]['name'],
              guardians[i]['relation'],
            ].where((v) => v?.isNotEmpty == true).join(' · '),
          ),
          _infoRow(
            icon: Icons.phone_outlined,
            label: 'Contact',
            value: [
              guardians[i]['phone'],
              guardians[i]['email'],
            ].where((v) => v?.isNotEmpty == true).join(' · ').isNotEmpty
                ? [guardians[i]['phone'], guardians[i]['email']].where((v) => v?.isNotEmpty == true).join(' · ')
                : 'Not provided',
          ),
        ],
        _divider(),
        Padding(
          padding: const EdgeInsets.symmetric(vertical: 12),
          child: Row(
            children: [
              Container(
                width: 38,
                height: 38,
                decoration: BoxDecoration(
                  color: parentLinked
                      ? AppTheme.teal.withOpacity(0.07)
                      : AppTheme.bgSecondary,
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Icon(
                  parentLinked ? Icons.link_rounded : Icons.link_off_rounded,
                  size: 18,
                  color: parentLinked ? AppTheme.teal : AppTheme.textMuted,
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      parentLinked ? 'Guardian account linked' : 'Guardian not linked',
                      style: GoogleFonts.dmSans(
                        fontSize: 13,
                        fontWeight: FontWeight.w600,
                        color: AppTheme.textPrimary,
                      ),
                    ),
                    const SizedBox(height: 2),
                    Text(
                      parentLinked
                          ? 'Guardian can access resident information'
                          : 'Generate invitation for guardian access',
                      style: GoogleFonts.dmSans(
                        fontSize: 10,
                        color: AppTheme.textMuted,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _buildFeeCard({
    required String feeStatus,
  }) {
    final feeDue = feeStatus == 'Due';
    final paid = feeStatus == 'Paid';
    final color = feeDue
        ? const Color(0xFFC07421)
        : paid
        ? const Color(0xFF3D7B53)
        : AppTheme.textMuted;

    return Container(
      padding: const EdgeInsets.all(17),
      decoration: BoxDecoration(
        color: AppTheme.card,
        borderRadius: BorderRadius.circular(20),
        border: Border.all(
          color: AppTheme.border,
        ),
      ),
      child: Column(
        children: [
          Row(
            children: [
              Container(
                width: 46,
                height: 46,
                decoration: BoxDecoration(
                  color: color.withOpacity(0.09),
                  borderRadius: BorderRadius.circular(14),
                ),
                child: Icon(
                  feeDue ? Icons.schedule_rounded : paid ? Icons.check_circle_rounded : Icons.receipt_long_outlined,
                  size: 22,
                  color: color,
                ),
              ),

              const SizedBox(width: 12),

              Expanded(
                child: Column(
                  crossAxisAlignment:
                      CrossAxisAlignment.start,
                  children: [
                    Text(
                      feeDue ? 'Payment Pending' : paid ? 'All dues cleared' : 'No fee invoice yet',
                      style: GoogleFonts.dmSans(
                        fontSize: 14,
                        fontWeight: FontWeight.w700,
                        color: AppTheme.textPrimary,
                      ),
                    ),
                    const SizedBox(height: 3),
                    Text(
                      feeDue ? 'Current month hostel fee is pending' : paid ? 'No pending hostel fee' : 'A fee invoice has not been generated for this resident.',
                      style: GoogleFonts.dmSans(
                        fontSize: 11,
                        color: AppTheme.textMuted,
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
                  color: color.withOpacity(0.09),
                  borderRadius: BorderRadius.circular(20),
                ),
                child: Text(
                  feeDue ? 'Due' : 'Paid',
                  style: GoogleFonts.dmSans(
                    fontSize: 9,
                    fontWeight: FontWeight.w700,
                    color: color,
                  ),
                ),
              ),
            ],
          ),

          const SizedBox(height: 17),

          Row(
            children: [
              Expanded(
                child: _feeMiniCard(
                  label: 'Monthly Fee',
                  value: 'PKR 15,000',
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: _feeMiniCard(
                  label: 'Due Date',
                  value: '10 Aug',
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _feeMiniCard({
    required String label,
    required String value,
  }) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: 12,
        vertical: 12,
      ),
      decoration: BoxDecoration(
        color: AppTheme.bgSecondary,
        borderRadius: BorderRadius.circular(14),
      ),
      child: Column(
        crossAxisAlignment:
            CrossAxisAlignment.start,
        children: [
          Text(
            value,
            style: GoogleFonts.dmSans(
              fontSize: 13,
              fontWeight: FontWeight.w700,
              color: AppTheme.textPrimary,
            ),
          ),
          const SizedBox(height: 2),
          Text(
            label,
            style: GoogleFonts.dmSans(
              fontSize: 10,
              color: AppTheme.textMuted,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildAccountCard(
    BuildContext context, {
    required bool isActive,
  }) {
    return _sectionCard(
      children: [
        _actionRow(
          icon: Icons.password_rounded,
          title: 'Generate Credentials',
          subtitle:
              'Create resident login username and password',
          color: AppTheme.teal,
          onTap: () {
            _temporaryMessage(
              context,
              'Credentials screen will be connected next.',
            );
          },
        ),
        _divider(),
        _actionRow(
          icon: Icons.key_rounded,
          title: 'Reset Password',
          subtitle:
              'Generate a new temporary password',
          color: const Color(0xFF3478B7),
          onTap: () {
            _temporaryMessage(
              context,
              'Password reset will be connected with backend later.',
            );
          },
        ),
        _divider(),
        _actionRow(
          icon: Icons.history_rounded,
          title: 'Login Activity',
          subtitle:
              'View recent account access',
          color: const Color(0xFF7D55B4),
          onTap: () {
            _temporaryMessage(
              context,
              'Login history will be connected later.',
            );
          },
        ),
        _divider(),
        _actionRow(
          icon: isActive
              ? Icons.lock_outline_rounded
              : Icons.lock_open_rounded,
          title: isActive
              ? 'Disable Login'
              : 'Enable Login',
          subtitle: isActive
              ? 'Temporarily prevent resident access'
              : 'Restore account access',
          color: const Color(0xFFC07421),
          onTap: () {
            _temporaryMessage(
              context,
              'Account status update will be connected later.',
            );
          },
        ),
      ],
    );
  }

  Widget _buildDangerZone(
    BuildContext context, {
    required bool isActive,
  }) {
    return Container(
      padding: const EdgeInsets.all(17),
      decoration: BoxDecoration(
        color: Colors.red.shade50,
        borderRadius: BorderRadius.circular(20),
        border: Border.all(
          color: Colors.red.shade100,
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Icon(
                Icons.warning_amber_rounded,
                color: Colors.red.shade600,
                size: 20,
              ),
              const SizedBox(width: 8),
              Text(
                'Resident Management',
                style: GoogleFonts.dmSans(
                  fontSize: 13,
                  fontWeight: FontWeight.w700,
                  color: Colors.red.shade700,
                ),
              ),
            ],
          ),

          const SizedBox(height: 7),

          Text(
            isActive
                ? 'Deactivate the resident when they leave the hostel. Their historical records will remain available.'
                : 'This resident account is currently inactive.',
            style: GoogleFonts.dmSans(
              fontSize: 11,
              height: 1.5,
              color: Colors.red.shade500,
            ),
          ),

          const SizedBox(height: 15),

          SizedBox(
            width: double.infinity,
            height: 46,
            child: OutlinedButton.icon(
              onPressed: () {
                _confirmDeactivate(
                  context,
                  isActive: isActive,
                );
              },
              icon: Icon(
                isActive
                    ? Icons.person_off_outlined
                    : Icons.person_add_alt_rounded,
                size: 17,
              ),
              label: Text(
                isActive
                    ? 'Deactivate Resident'
                    : 'Reactivate Resident',
                style: GoogleFonts.dmSans(
                  fontWeight: FontWeight.w700,
                  fontSize: 12,
                ),
              ),
              style: OutlinedButton.styleFrom(
                foregroundColor: Colors.red.shade600,
                side: BorderSide(
                  color: Colors.red.shade300,
                ),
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

  Widget _sectionCard({
    required List<Widget> children,
  }) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: 16,
        vertical: 4,
      ),
      decoration: BoxDecoration(
        color: AppTheme.card,
        borderRadius: BorderRadius.circular(20),
        border: Border.all(
          color: AppTheme.border,
          width: 0.6,
        ),
      ),
      child: Column(
        children: children,
      ),
    );
  }

  Widget _infoRow({
    required IconData icon,
    required String label,
    required String value,
  }) {
    return Padding(
      padding: const EdgeInsets.symmetric(
        vertical: 13,
      ),
      child: Row(
        children: [
          Container(
            width: 38,
            height: 38,
            decoration: BoxDecoration(
              color: AppTheme.teal.withOpacity(0.06),
              borderRadius: BorderRadius.circular(11),
            ),
            child: Icon(
              icon,
              size: 18,
              color: AppTheme.teal,
            ),
          ),

          const SizedBox(width: 12),

          Expanded(
            child: Column(
              crossAxisAlignment:
                  CrossAxisAlignment.start,
              children: [
                Text(
                  label,
                  style: GoogleFonts.dmSans(
                    fontSize: 10,
                    color: AppTheme.textMuted,
                  ),
                ),
                const SizedBox(height: 2),
                Text(
                  value,
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.dmSans(
                    fontSize: 13,
                    fontWeight: FontWeight.w600,
                    color: AppTheme.textPrimary,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _actionRow({
    required IconData icon,
    required String title,
    required String subtitle,
    required Color color,
    required VoidCallback onTap,
  }) {
    return Material(
      color: Colors.transparent,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(14),
        child: Padding(
          padding: const EdgeInsets.symmetric(
            vertical: 12,
          ),
          child: Row(
            children: [
              Container(
                width: 40,
                height: 40,
                decoration: BoxDecoration(
                  color: color.withOpacity(0.08),
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Icon(
                  icon,
                  size: 19,
                  color: color,
                ),
              ),

              const SizedBox(width: 12),

              Expanded(
                child: Column(
                  crossAxisAlignment:
                      CrossAxisAlignment.start,
                  children: [
                    Text(
                      title,
                      style: GoogleFonts.dmSans(
                        fontSize: 13,
                        fontWeight: FontWeight.w600,
                        color: AppTheme.textPrimary,
                      ),
                    ),
                    const SizedBox(height: 2),
                    Text(
                      subtitle,
                      style: GoogleFonts.dmSans(
                        fontSize: 10,
                        color: AppTheme.textMuted,
                      ),
                    ),
                  ],
                ),
              ),

              Icon(
                Icons.chevron_right_rounded,
                color: AppTheme.textMuted,
                size: 20,
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _divider() {
    return Divider(
      height: 1,
      thickness: 0.6,
      color: AppTheme.border,
    );
  }

  Widget _menuTile(
    BuildContext context, {
    required IconData icon,
    required String title,
    required VoidCallback onTap,
  }) {
    return ListTile(
      onTap: onTap,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(14),
      ),
      leading: Container(
        width: 40,
        height: 40,
        decoration: BoxDecoration(
          color: AppTheme.teal.withOpacity(0.07),
          borderRadius: BorderRadius.circular(12),
        ),
        child: Icon(
          icon,
          color: AppTheme.teal,
          size: 19,
        ),
      ),
      title: Text(
        title,
        style: GoogleFonts.dmSans(
          fontSize: 13,
          fontWeight: FontWeight.w600,
          color: AppTheme.textPrimary,
        ),
      ),
      trailing: const Icon(
        Icons.chevron_right_rounded,
      ),
    );
  }

  void _confirmDeactivate(
    BuildContext context, {
    required bool isActive,
  }) {
    showDialog(
      context: context,
      builder: (dialogContext) {
        return AlertDialog(
          backgroundColor: AppTheme.bg,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(22),
          ),
          title: Text(
            isActive
                ? 'Deactivate Resident?'
                : 'Reactivate Resident?',
            style: GoogleFonts.dmSans(
              fontSize: 20,
              fontWeight: FontWeight.w700,
              color: AppTheme.textPrimary,
            ),
          ),
          content: Text(
            isActive
                ? 'The resident will no longer be able to login, but their records will remain available.'
                : 'This resident will regain access to their StayBuddy account.',
            style: GoogleFonts.dmSans(
              fontSize: 12,
              height: 1.5,
              color: AppTheme.textMuted,
            ),
          ),
          actions: [
            TextButton(
              onPressed: () {
                Navigator.pop(dialogContext);
              },
              child: Text(
                'Cancel',
                style: GoogleFonts.dmSans(
                  color: AppTheme.textMuted,
                ),
              ),
            ),
            ElevatedButton(
              onPressed: () {
                Navigator.pop(dialogContext);

                _temporaryMessage(
                  context,
                  isActive
                      ? 'Resident deactivation will be connected to backend later.'
                      : 'Resident reactivation will be connected to backend later.',
                );
              },
              style: ElevatedButton.styleFrom(
                backgroundColor: isActive
                    ? Colors.red.shade600
                    : AppTheme.teal,
                foregroundColor: Colors.white,
                elevation: 0,
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(13),
                ),
              ),
              child: Text(
                isActive
                    ? 'Deactivate'
                    : 'Reactivate',
                style: GoogleFonts.dmSans(
                  fontWeight: FontWeight.w700,
                  fontSize: 12,
                ),
              ),
            ),
          ],
        );
      },
    );
  }

  void _temporaryMessage(
    BuildContext context,
    String message,
  ) {
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(
        SnackBar(
          behavior: SnackBarBehavior.floating,
          backgroundColor: const Color(0xFF123F40),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(15),
          ),
          content: Text(
            message,
            style: GoogleFonts.dmSans(
              color: Colors.white,
            ),
          ),
        ),
      );
  }
}
