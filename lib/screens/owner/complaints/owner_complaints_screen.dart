import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../../api.dart';
import '../../../theme.dart';
import '../../../widgets/owner_feature_frame.dart';
import '../../../widgets/responsive_shell.dart';

class OwnerComplaintsScreen extends StatefulWidget {
  final String hostelName;
  final VoidCallback? onBackToDashboard;

  const OwnerComplaintsScreen({
    super.key,
    required this.hostelName,
    this.onBackToDashboard,
  });

  @override
  State<OwnerComplaintsScreen> createState() => _OwnerComplaintsScreenState();
}

class _OwnerComplaintsScreenState extends State<OwnerComplaintsScreen> {
  List<Map<String, dynamic>> _complaints = [];
  String _filter = 'All';
  bool _loading = true;
  String? _error;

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
      final rows = await Api().getOwnerComplaints();
      if (!mounted) return;
      setState(() {
        _complaints = rows
            .whereType<Map>()
            .map((row) => Map<String, dynamic>.from(row))
            .where((row) =>
                row['hostel_name']?.toString().trim().toLowerCase() ==
                widget.hostelName.trim().toLowerCase())
            .toList();
        _loading = false;
      });
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _loading = false;
        _error = 'Could not load complaints.';
      });
    }
  }

  bool _isResolved(Map<String, dynamic> row) {
    final status = row['status']?.toString().toLowerCase();
    return status == 'resolved' || status == 'closed';
  }

  List<Map<String, dynamic>> get _visible => _complaints.where((row) {
        final status = row['status']?.toString().toLowerCase() ?? 'open';
        return _filter == 'All' ||
            (_filter == 'Open' && (status == 'open' || status == 'in_progress')) ||
            (_filter == 'Resolved' && (status == 'resolved' || status == 'closed'));
      }).toList();

  @override
  Widget build(BuildContext context) {
    return ResponsiveShell(
      child: Scaffold(
        backgroundColor: Colors.transparent,
        body: OwnerFeatureFrame(
          child: RefreshIndicator(
            color: AppTheme.teal,
            onRefresh: _load,
            child: CustomScrollView(
              physics: const AlwaysScrollableScrollPhysics(
                parent: BouncingScrollPhysics(),
              ),
              slivers: [
                SliverToBoxAdapter(child: _header()),
                SliverPadding(
                  padding: const EdgeInsets.fromLTRB(18, 18, 18, 0),
                  sliver: SliverToBoxAdapter(child: _summary()),
                ),
                SliverPadding(
                  padding: const EdgeInsets.fromLTRB(18, 18, 18, 0),
                  sliver: SliverToBoxAdapter(child: _filters()),
                ),
                SliverPadding(
                  padding: const EdgeInsets.fromLTRB(18, 22, 18, 10),
                  sliver: SliverToBoxAdapter(
                    child: Text(
                      'All complaints',
                      style: GoogleFonts.dmSans(
                        fontSize: 22,
                        fontWeight: FontWeight.w700,
                        color: Colors.white,
                      ),
                    ),
                  ),
                ),
                if (_loading)
                  const SliverFillRemaining(
                    child: Center(
                      child: CircularProgressIndicator(color: AppTheme.tealMint),
                    ),
                  )
                else if (_error != null)
                  SliverFillRemaining(child: _message(_error!, Icons.error_outline_rounded))
                else if (_visible.isEmpty)
                  SliverFillRemaining(child: _message('No ${_filter == 'All' ? '' : _filter.toLowerCase()} complaints found.', Icons.verified_outlined))
                else
                  SliverPadding(
                    padding: const EdgeInsets.fromLTRB(18, 0, 18, 42),
                    sliver: SliverList.separated(
                      itemCount: _visible.length,
                      separatorBuilder: (_, __) => const SizedBox(height: 12),
                      itemBuilder: (_, index) => _complaintCard(_visible[index]),
                    ),
                  ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _header() => Container(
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
                Row(children: [
                  _circleButton(Icons.arrow_back_rounded, () {
                    if (widget.onBackToDashboard != null) {
                      widget.onBackToDashboard!();
                    } else {
                      Navigator.of(context).maybePop();
                    }
                  }),
                  const Spacer(),
                  _circleButton(Icons.refresh_rounded, _load),
                ]),
                const SizedBox(height: 22),
                Text('Complaints', style: GoogleFonts.dmSans(fontSize: 32, fontWeight: FontWeight.w700, color: Colors.white)),
                const SizedBox(height: 5),
                Text('Track student complaints and warden resolutions', style: GoogleFonts.dmSans(fontSize: 13, color: Colors.white70)),
              ],
            ),
          ),
        ),
      );

  Widget _circleButton(IconData icon, VoidCallback onTap) => Material(
        color: Colors.transparent,
        child: InkWell(
          onTap: onTap,
          customBorder: const CircleBorder(),
          child: Container(
            width: 42,
            height: 42,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: Colors.white.withOpacity(.13),
              border: Border.all(color: Colors.white.withOpacity(.2)),
            ),
            child: Icon(icon, color: Colors.white, size: 20),
          ),
        ),
      );

  Widget _summary() {
    final open = _complaints.where((row) => !_isResolved(row)).length;
    final resolved = _complaints.where(_isResolved).length;
    return Container(
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: OwnerFeaturePalette.surface,
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: OwnerFeaturePalette.border),
      ),
      child: Row(children: [
        _count('Total', _complaints.length, AppTheme.teal),
        _divider(),
        _count('Open', open, const Color(0xFFC07421)),
        _divider(),
        _count('Resolved', resolved, const Color(0xFF3D7B53)),
      ]),
    );
  }

  Widget _count(String label, int value, Color color) => Expanded(
        child: Column(children: [
          Text('$value', style: GoogleFonts.dmSans(fontSize: 20, fontWeight: FontWeight.w800, color: color)),
          const SizedBox(height: 3),
          Text(label, style: GoogleFonts.dmSans(fontSize: 10, color: OwnerFeaturePalette.textMuted)),
        ]),
      );

  Widget _divider() => Container(width: 1, height: 38, color: OwnerFeaturePalette.border);

  Widget _filters() => Row(
        children: ['All', 'Open', 'Resolved'].map((filter) {
          final selected = filter == _filter;
          return Expanded(
            child: Padding(
              padding: EdgeInsets.only(right: filter == 'Resolved' ? 0 : 8),
              child: OutlinedButton(
                onPressed: () => setState(() => _filter = filter),
                style: OutlinedButton.styleFrom(
                  minimumSize: const Size.fromHeight(40),
                  padding: const EdgeInsets.symmetric(horizontal: 6),
                  backgroundColor: selected ? AppTheme.teal : Colors.transparent,
                  foregroundColor: selected ? Colors.white : Colors.white70,
                  side: BorderSide(color: selected ? AppTheme.teal : OwnerFeaturePalette.border),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
                ),
                child: FittedBox(fit: BoxFit.scaleDown, child: Text(filter, maxLines: 1, softWrap: false, style: GoogleFonts.dmSans(fontSize: 11, fontWeight: FontWeight.w700))),
              ),
            ),
          );
        }).toList(),
      );

  Widget _message(String text, IconData icon) => Center(
        child: Padding(
          padding: const EdgeInsets.all(30),
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            Icon(icon, color: AppTheme.tealMint, size: 42),
            const SizedBox(height: 12),
            Text(text, textAlign: TextAlign.center, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13)),
          ]),
        ),
      );

  Widget _complaintCard(Map<String, dynamic> complaint) {
    final resolved = _isResolved(complaint);
    final anonymous = complaint['is_anonymous'] == true ||
        complaint['is_anonymous']?.toString().toLowerCase() == 'true' ||
        complaint['student_name']?.toString().toLowerCase() == 'anonymous resident';
    final status = resolved ? 'Resolved' : (complaint['status']?.toString() == 'in_progress' ? 'In progress' : 'Open');
    final statusColor = resolved ? const Color(0xFF3D7B53) : const Color(0xFFC07421);
    final place = (anonymous ? <dynamic>[] : [complaint['floor_label'], complaint['room_number'], complaint['bed_number'] == null ? null : 'Bed ${complaint['bed_number']}'])
        .where((value) => value != null && value.toString().trim().isNotEmpty)
        .join(' · ');
    return Material(
      color: Colors.transparent,
      child: InkWell(
        onTap: () => _viewComplaint(complaint),
        borderRadius: BorderRadius.circular(20),
        child: Container(
          padding: const EdgeInsets.all(16),
          decoration: BoxDecoration(color: OwnerFeaturePalette.surface, borderRadius: BorderRadius.circular(20), border: Border.all(color: OwnerFeaturePalette.border)),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Row(children: [
              Container(width: 40, height: 40, decoration: BoxDecoration(color: statusColor.withOpacity(.12), borderRadius: BorderRadius.circular(12)), child: Icon(resolved ? Icons.check_circle_rounded : Icons.report_problem_outlined, color: statusColor)),
              const SizedBox(width: 11),
              Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text(complaint['student_name']?.toString() ?? 'Student', style: GoogleFonts.dmSans(fontSize: 13, fontWeight: FontWeight.w700, color: OwnerFeaturePalette.text)),
                Text(anonymous ? 'Submitted anonymously' : (place.isEmpty ? 'Room details not set' : place), style: GoogleFonts.dmSans(fontSize: 10, color: OwnerFeaturePalette.textMuted)),
              ])),
              Text(status, style: GoogleFonts.dmSans(fontSize: 10, fontWeight: FontWeight.w700, color: statusColor)),
            ]),
            const SizedBox(height: 12),
            Text(complaint['category']?.toString() ?? 'Complaint', style: GoogleFonts.dmSans(fontSize: 11, fontWeight: FontWeight.w700, color: AppTheme.teal)),
            if ((complaint['description']?.toString() ?? '').isNotEmpty) ...[
              const SizedBox(height: 3),
              Text(complaint['description'].toString(), maxLines: 2, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(fontSize: 11, color: OwnerFeaturePalette.textMuted)),
            ],
            const SizedBox(height: 10),
            _timestampLine(
              Icons.schedule_rounded,
              'Registered',
              complaint['created_at'],
            ),
            if (resolved)
              _timestampLine(
                Icons.check_circle_outline_rounded,
                'Resolved',
                complaint['resolution_recorded_at'] ?? complaint['resolved_at'],
              ),
            const SizedBox(height: 11),
            Row(children: [
              Icon(resolved ? Icons.person_outline_rounded : Icons.assignment_ind_outlined, size: 15, color: AppTheme.teal),
              const SizedBox(width: 6),
              Expanded(child: Text(
                resolved
                    ? 'Resolved by ${complaint['resolved_by_warden_name'] ?? complaint['assigned_warden_name'] ?? 'Warden'}'
                    : complaint['assigned_warden_name'] == null ? 'Not assigned to a warden yet' : 'Assigned to ${complaint['assigned_warden_name']}',
                maxLines: 1, overflow: TextOverflow.ellipsis,
                style: GoogleFonts.dmSans(fontSize: 10, fontWeight: FontWeight.w600, color: OwnerFeaturePalette.text),
              )),
              const Icon(Icons.chevron_right_rounded, color: AppTheme.teal),
            ]),
          ]),
        ),
      ),
    );
  }

  void _viewComplaint(Map<String, dynamic> complaint) {
    final resolved = _isResolved(complaint);
    final anonymous = complaint['is_anonymous'] == true ||
        complaint['is_anonymous']?.toString().toLowerCase() == 'true' ||
        complaint['student_name']?.toString().toLowerCase() == 'anonymous resident';
    showModalBottomSheet(
      context: context,
      isScrollControlled: true,
      backgroundColor: Colors.transparent,
      builder: (_) => SafeArea(
        top: false,
        child: Container(
          margin: const EdgeInsets.all(12),
          padding: const EdgeInsets.fromLTRB(20, 12, 20, 24),
          decoration: BoxDecoration(color: OwnerFeaturePalette.surfaceStrong, borderRadius: BorderRadius.circular(28)),
          child: SingleChildScrollView(child: Column(crossAxisAlignment: CrossAxisAlignment.start, mainAxisSize: MainAxisSize.min, children: [
            Center(child: Container(width: 42, height: 4, decoration: BoxDecoration(color: OwnerFeaturePalette.border, borderRadius: BorderRadius.circular(3)))),
            const SizedBox(height: 18),
            Text(complaint['category']?.toString() ?? 'Complaint', style: GoogleFonts.dmSans(fontSize: 24, fontWeight: FontWeight.w700, color: OwnerFeaturePalette.text)),
            const SizedBox(height: 6),
            Text(anonymous ? 'Submitted anonymously' : 'Submitted by ${complaint['student_name'] ?? 'Student'}', style: GoogleFonts.dmSans(fontSize: 11, color: OwnerFeaturePalette.textMuted)),
            const SizedBox(height: 16),
            if (!anonymous) _detail('Student location', '${complaint['floor_label'] ?? 'Floor not set'} · Room ${complaint['room_number'] ?? 'not set'} · Bed ${complaint['bed_number'] ?? 'not set'}'),
            _detail('Status', resolved ? 'Resolved' : (complaint['status']?.toString() ?? 'Open')),
            _detail('Warden', resolved ? (complaint['resolved_by_warden_name'] ?? complaint['assigned_warden_name'] ?? 'Not recorded').toString() : (complaint['assigned_warden_name'] ?? 'Not assigned').toString()),
            _detail('Registered', _formatDateTime(complaint['created_at'])),
            if (resolved)
              _detail(
                'Resolved',
                _formatDateTime(
                  complaint['resolution_recorded_at'] ?? complaint['resolved_at'],
                ),
              ),
            const SizedBox(height: 14),
            Text('Complaint details', style: GoogleFonts.dmSans(fontSize: 12, fontWeight: FontWeight.w700, color: OwnerFeaturePalette.text)),
            const SizedBox(height: 5),
            Text(complaint['description']?.toString() ?? 'No description supplied.', style: GoogleFonts.dmSans(fontSize: 11, height: 1.45, color: OwnerFeaturePalette.textMuted)),
            if (resolved) ...[
              const SizedBox(height: 16),
              Text('Resolution', style: GoogleFonts.dmSans(fontSize: 12, fontWeight: FontWeight.w700, color: const Color(0xFF3D7B53))),
              const SizedBox(height: 5),
              Text(complaint['safe_resolution_summary']?.toString() ?? 'Marked resolved by the warden.', style: GoogleFonts.dmSans(fontSize: 11, height: 1.45, color: OwnerFeaturePalette.textMuted)),
            ],
          ])),
        ),
      ),
    );
  }

  Widget _detail(String label, String value) => Padding(
        padding: const EdgeInsets.only(bottom: 10),
        child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
          SizedBox(width: 105, child: Text(label, style: GoogleFonts.dmSans(fontSize: 10, color: OwnerFeaturePalette.textMuted))),
          Expanded(child: Text(value, style: GoogleFonts.dmSans(fontSize: 11, fontWeight: FontWeight.w600, color: OwnerFeaturePalette.text))),
        ]),
      );

  Widget _timestampLine(IconData icon, String label, dynamic raw) {
    final value = _formatDateTime(raw);
    if (value == 'Not recorded') return const SizedBox.shrink();
    return Padding(
      padding: const EdgeInsets.only(bottom: 5),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(icon, size: 13, color: AppTheme.tealMint),
          const SizedBox(width: 7),
          Text(
            '$label: ',
            style: GoogleFonts.dmSans(
              fontSize: 10,
              color: OwnerFeaturePalette.textMuted,
            ),
          ),
          Expanded(
            child: Text(
              value,
              style: GoogleFonts.dmSans(
                fontSize: 10,
                color: OwnerFeaturePalette.textMuted,
              ),
            ),
          ),
        ],
      ),
    );
  }

  String _formatDateTime(dynamic raw) {
    final parsed = DateTime.tryParse(raw?.toString() ?? '');
    if (parsed == null) return 'Not recorded';
    final date = parsed.toLocal();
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
}
