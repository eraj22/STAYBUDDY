import 'dart:convert' show utf8;
import 'dart:typed_data' show Uint8List;
import '../../../utils/save_bytes.dart';

import 'package:flutter/material.dart';
import 'package:csv/csv.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:pdf/widgets.dart' as pw;
import 'package:printing/printing.dart';
import '../../../api.dart';
import '../../../theme.dart';
import '../../../utils/currency.dart';
import '../../../widgets/owner_feature_frame.dart';
import '../../../widgets/responsive_shell.dart';

class OwnerReportsScreen extends StatefulWidget {
  final String hostelName;
  final VoidCallback? onBackToDashboard;

  const OwnerReportsScreen({
    super.key,
    required this.hostelName,
    this.onBackToDashboard,
  });

  @override
  State<OwnerReportsScreen> createState() => _OwnerReportsScreenState();
}

class _OwnerReportsScreenState extends State<OwnerReportsScreen> {
  String _selectedRange = 'This Month';

  final List<String> _ranges = [
    'This Week',
    'This Month',
    '3 Months',
    '6 Months',
    'This Year',
  ];

  List<Map<String, dynamic>> _monthlyRevenue = [];
  List<Map<String, dynamic>> _studentGrowth = [];

  bool _isLoadingReports = true;
  String? _reportsError;
  List<Map<String, dynamic>> _complaints = [];
  List<Map<String, dynamic>> _roomPerformance = [];
  List<Map<String, dynamic>> _registeredStudents = [];

  int _totalStudents = 0;
  int _occupiedBeds = 0;
  int _totalBeds = 0;
  int _monthlyRevenueAmount = 0;
  int _feesCollected = 0;
  int _feesPending = 0;
  int _newAdmissions = 0;
  int _attendanceScanned = 0;
  int _attendanceResidents = 0;
  int _attendancePercentage = 0;
  double get _occupancy => _totalBeds == 0 ? 0 : _occupiedBeds / _totalBeds;

  int get _occupancyPercent => (_occupancy * 100).round();

  int _asInt(dynamic value) => num.tryParse('${value ?? 0}')?.toInt() ?? 0;

  double _asDouble(dynamic value) =>
      num.tryParse('${value ?? 0}')?.toDouble() ?? 0;

  @override
  void initState() {
    super.initState();
    _loadReports();
  }

  Future<void> _loadReports() async {
    if (mounted) {
      setState(() {
        _isLoadingReports = true;
        _reportsError = null;
      });
    }

    try {
      final response = await Api().getOwnerReports(range: const {
        'This Week': 'week',
        'This Month': 'month',
        '3 Months': '3m',
        '6 Months': '6m',
        'This Year': 'year',
      }[_selectedRange]);

      final reportsRaw = response['reports'];

      if (reportsRaw is! List || reportsRaw.isEmpty) {
        throw Exception('No report data found');
      }

      Map<String, dynamic>? report;

      for (final item in reportsRaw) {
        if (item is Map) {
          final data = Map<String, dynamic>.from(item);

          if (data['hostel_name']?.toString().trim().toLowerCase() ==
              widget.hostelName.trim().toLowerCase()) {
            report = data;
            break;
          }
        }
      }

      report ??= Map<String, dynamic>.from(reportsRaw.first as Map);
      final Map<String, dynamic> reportData = report;
      final attendanceToday = reportData['attendance_today'] is Map
          ? Map<String, dynamic>.from(reportData['attendance_today'] as Map)
          : <String, dynamic>{};

      final monthlyRevenue = List<dynamic>.from(
        reportData['monthly_revenue'] ?? [],
      );

      final studentGrowth = List<dynamic>.from(
        reportData['student_growth'] ?? [],
      );

      if (!mounted) return;

      setState(() {
        _monthlyRevenue = monthlyRevenue
            .whereType<Map>()
            .map((e) => Map<String, dynamic>.from(e))
            .toList();

        _studentGrowth = studentGrowth
            .whereType<Map>()
            .map((e) => Map<String, dynamic>.from(e))
            .toList();

        _complaints = List<dynamic>.from(reportData['recent_complaints'] ?? const [])
            .whereType<Map>()
            .map((row) => Map<String, dynamic>.from(row))
            .toList();
        _roomPerformance = List<dynamic>.from(reportData['room_performance'] ?? const [])
            .whereType<Map>()
            .map((row) => Map<String, dynamic>.from(row))
            .toList();

        _totalStudents = _asInt(reportData['students']);

        _occupiedBeds = _asInt(reportData['occupied']);

        _totalBeds = _asInt(reportData['total']);

        _monthlyRevenueAmount = _asInt(reportData['revenue']);

        _feesCollected = _asInt(reportData['fees_collected']);
        _feesPending = _asInt(reportData['fees_pending']);
        _attendanceScanned = _asInt(attendanceToday['scanned']);
        _attendanceResidents = _asInt(attendanceToday['total']);
        _attendancePercentage = _asInt(attendanceToday['percentage']);
        _registeredStudents = List<dynamic>.from(
          reportData['registered_students'] ?? const [],
        ).whereType<Map>().map((row) => Map<String, dynamic>.from(row)).toList();
        _newAdmissions = _asInt(reportData['new_admissions']);

        _isLoadingReports = false;
      });
    } catch (e) {
      if (!mounted) return;

      setState(() {
        _isLoadingReports = false;
        _reportsError = e.toString();
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    if (_isLoadingReports) {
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

    if (_reportsError != null) {
      return ResponsiveShell(
        child: Scaffold(
          backgroundColor: Colors.transparent,
          body: OwnerFeatureFrame(
            child: Center(
              child: Padding(
                padding: const EdgeInsets.all(24),
                child: Text(
                  'Could not load reports.\n$_reportsError',
                  textAlign: TextAlign.center,
                  style: const TextStyle(color: Colors.white),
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
        body: OwnerFeatureFrame(
          child: CustomScrollView(
            physics: const BouncingScrollPhysics(),
            slivers: [
              SliverToBoxAdapter(child: _buildHeader()),

              SliverPadding(
                padding: const EdgeInsets.fromLTRB(18, 18, 18, 0),
                sliver: SliverToBoxAdapter(child: _buildRangeSelector()),
              ),

              SliverPadding(
                padding: const EdgeInsets.fromLTRB(18, 18, 18, 0),
                sliver: SliverToBoxAdapter(child: _buildSummaryGrid()),
              ),

              SliverPadding(
                padding: const EdgeInsets.fromLTRB(18, 24, 18, 10),
                sliver: SliverToBoxAdapter(
                  child: _sectionTitle(
                    title: 'Occupancy',
                    subtitle: 'Current room and bed utilization',
                  ),
                ),
              ),

              SliverPadding(
                padding: const EdgeInsets.symmetric(horizontal: 18),
                sliver: SliverToBoxAdapter(child: _buildOccupancyCard()),
              ),

              SliverPadding(
                padding: const EdgeInsets.fromLTRB(18, 24, 18, 10),
                sliver: SliverToBoxAdapter(
                  child: _sectionTitle(
                    title: 'Revenue Trend',
                    subtitle: 'Monthly hostel income',
                  ),
                ),
              ),

              SliverPadding(
                padding: const EdgeInsets.symmetric(horizontal: 18),
                sliver: SliverToBoxAdapter(child: _buildRevenueChart()),
              ),

              SliverPadding(
                padding: const EdgeInsets.fromLTRB(18, 24, 18, 10),
                sliver: SliverToBoxAdapter(
                  child: _sectionTitle(
                    title: 'Resident Growth',
                    subtitle: 'Admissions over recent months',
                  ),
                ),
              ),

              SliverPadding(
                padding: const EdgeInsets.symmetric(horizontal: 18),
                sliver: SliverToBoxAdapter(child: _buildStudentGrowth()),
              ),

              SliverPadding(
                padding: const EdgeInsets.fromLTRB(18, 24, 18, 10),
                sliver: SliverToBoxAdapter(
                  child: _sectionTitle(
                    title: 'Fee Collection',
                    subtitle: 'Paid and pending hostel fees',
                  ),
                ),
              ),

              SliverPadding(
                padding: const EdgeInsets.symmetric(horizontal: 18),
                sliver: SliverToBoxAdapter(child: _buildFeeCollectionCard()),
              ),

              SliverPadding(
                padding: const EdgeInsets.fromLTRB(18, 24, 18, 10),
                sliver: SliverToBoxAdapter(
                  child: _sectionTitle(
                    title: 'Complaints',
                    subtitle: 'Complaint resolution status',
                  ),
                ),
              ),

              SliverPadding(
                padding: const EdgeInsets.symmetric(horizontal: 18),
                sliver: SliverToBoxAdapter(child: _buildComplaintCard()),
              ),

              SliverPadding(
                padding: const EdgeInsets.fromLTRB(18, 24, 18, 10),
                sliver: SliverToBoxAdapter(
                  child: _sectionTitle(
                    title: 'Room Performance',
                    subtitle: 'Occupancy and revenue by room',
                  ),
                ),
              ),

              SliverPadding(
                padding: const EdgeInsets.symmetric(horizontal: 18),
                sliver: SliverToBoxAdapter(child: _buildRoomPerformance()),
              ),

              const SliverToBoxAdapter(child: SizedBox(height: 40)),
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
                    icon: Icons.download_outlined,
                    onTap: _showExportSheet,
                  ),
                ],
              ),

              const SizedBox(height: 22),

              Text(
                'Reports & Analytics',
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

  Widget _buildRangeSelector() {
    return SizedBox(
      height: 40,
      child: ListView.separated(
        scrollDirection: Axis.horizontal,
        itemCount: _ranges.length,
        separatorBuilder: (_, __) => const SizedBox(width: 8),
        itemBuilder: (context, index) {
          final range = _ranges[index];
          final selected = range == _selectedRange;

          return GestureDetector(
            onTap: () {
              if (range == _selectedRange) return;
              setState(() {
                _selectedRange = range;
              });
              _loadReports();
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
                range,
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

  Widget _buildSummaryGrid() {
    final items = [
      _ReportStat(
        title: 'Residents',
        value: '$_totalStudents',
        subtitle: '+$_newAdmissions in ${_selectedRange.toLowerCase()}',
        icon: Icons.groups_rounded,
        color: AppTheme.teal,
        background: AppTheme.teal.withOpacity(0.07),
      ),
      _ReportStat(
        title: 'Occupancy',
        value: '$_occupancyPercent%',
        subtitle: '$_occupiedBeds of $_totalBeds beds',
        icon: Icons.bed_rounded,
        color: const Color(0xFF3D7B53),
        background: const Color(0xFFEDF6EF),
      ),
      _ReportStat(
        title: 'Revenue',
        value: formatPkr(_monthlyRevenueAmount),
        subtitle: 'Based on recorded payments',
        icon: Icons.payments_rounded,
        color: const Color(0xFF3478B7),
        background: const Color(0xFFEAF3FB),
      ),
      _ReportStat(
        title: 'Pending Fees',
        value: formatPkr(_feesPending),
        subtitle: _feesPending > 0
            ? 'Awaiting rent payments'
            : 'No pending rent',
        icon: Icons.receipt_long_rounded,
        color: const Color(0xFFC07421),
        background: const Color(0xFFFFF4E6),
      ),
      _ReportStat(
        title: 'Today’s Attendance',
        value: '$_attendancePercentage%',
        subtitle: '$_attendanceScanned of $_attendanceResidents residents scanned',
        icon: Icons.fact_check_rounded,
        color: const Color(0xFF188A72),
        background: const Color(0xFFE8F6F1),
      ),
    ];

    return LayoutBuilder(
      builder: (context, constraints) {
        final cardWidth = (constraints.maxWidth - 12) / 2;

        return Wrap(
          spacing: 12,
          runSpacing: 12,
          children: items.map((item) {
            return SizedBox(width: cardWidth, child: _reportStatCard(item));
          }).toList(),
        );
      },
    );
  }

  Widget _reportStatCard(_ReportStat item) {
    return Container(
      padding: const EdgeInsets.all(15),
      decoration: BoxDecoration(
        color: OwnerFeaturePalette.surface,
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: OwnerFeaturePalette.border, width: 0.6),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Container(
            width: 42,
            height: 42,
            decoration: BoxDecoration(
              color: item.background,
              borderRadius: BorderRadius.circular(13),
            ),
            child: Icon(item.icon, size: 20, color: item.color),
          ),

          const SizedBox(height: 12),

          Text(
            item.value,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: GoogleFonts.dmSans(
              fontSize: 18,
              fontWeight: FontWeight.w700,
              color: OwnerFeaturePalette.text,
            ),
          ),

          const SizedBox(height: 2),

          Text(
            item.title,
            style: GoogleFonts.dmSans(
              fontSize: 10,
              color: OwnerFeaturePalette.textMuted,
            ),
          ),

        ],
      ),
    );
  }

  Widget _sectionTitle({required String title, required String subtitle}) {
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
          style: GoogleFonts.dmSans(fontSize: 11, color: Colors.white70),
        ),
      ],
    );
  }

  Widget _buildOccupancyCard() {
    return Container(
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: OwnerFeaturePalette.surface,
        borderRadius: BorderRadius.circular(22),
        border: Border.all(color: OwnerFeaturePalette.border),
      ),
      child: Column(
        children: [
          Row(
            children: [
              SizedBox(
                width: 92,
                height: 92,
                child: Stack(
                  alignment: Alignment.center,
                  children: [
                    SizedBox(
                      width: 92,
                      height: 92,
                      child: CircularProgressIndicator(
                        value: _occupancy,
                        strokeWidth: 9,
                        backgroundColor: AppTheme.teal.withOpacity(0.08),
                        valueColor: const AlwaysStoppedAnimation<Color>(
                          AppTheme.teal,
                        ),
                      ),
                    ),
                    Column(
                      mainAxisAlignment: MainAxisAlignment.center,
                      children: [
                        Text(
                          '$_occupancyPercent%',
                          style: GoogleFonts.dmSans(
                            fontSize: 18,
                            fontWeight: FontWeight.w800,
                            color: OwnerFeaturePalette.text,
                          ),
                        ),
                        Text(
                          'occupied',
                          style: GoogleFonts.dmSans(
                            fontSize: 9,
                            color: OwnerFeaturePalette.textMuted,
                          ),
                        ),
                      ],
                    ),
                  ],
                ),
              ),

              const SizedBox(width: 18),

              Expanded(
                child: Column(
                  children: [
                    _occupancyRow(
                      label: 'Occupied Beds',
                      value: '$_occupiedBeds',
                      color: AppTheme.teal,
                    ),
                    const SizedBox(height: 12),
                    _occupancyRow(
                      label: 'Available Beds',
                      value: '${_totalBeds - _occupiedBeds}',
                      color: const Color(0xFF3D7B53),
                    ),
                    const SizedBox(height: 12),
                    _occupancyRow(
                      label: 'Total Beds',
                      value: '$_totalBeds',
                      color: OwnerFeaturePalette.textMuted,
                    ),
                  ],
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _occupancyRow({
    required String label,
    required String value,
    required Color color,
  }) {
    return Row(
      children: [
        Container(
          width: 9,
          height: 9,
          decoration: BoxDecoration(color: color, shape: BoxShape.circle),
        ),
        const SizedBox(width: 8),
        Expanded(
          child: Text(
            label,
            style: GoogleFonts.dmSans(
              fontSize: 11,
              color: OwnerFeaturePalette.textMuted,
            ),
          ),
        ),
        Text(
          value,
          style: GoogleFonts.dmSans(
            fontSize: 12,
            fontWeight: FontWeight.w700,
            color: OwnerFeaturePalette.text,
          ),
        ),
      ],
    );
  }

  Widget _buildRevenueChart() {
    final maxValue = _monthlyRevenue
        .map((e) => _asInt(e['value']))
        .reduce((a, b) => a > b ? a : b);

    return Container(
      padding: const EdgeInsets.fromLTRB(16, 18, 16, 14),
      decoration: BoxDecoration(
        color: OwnerFeaturePalette.surface,
        borderRadius: BorderRadius.circular(22),
        border: Border.all(color: OwnerFeaturePalette.border),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Text(
                'PKR ${_formatAmount(_monthlyRevenueAmount)}',
                style: GoogleFonts.dmSans(
                  fontSize: 20,
                  fontWeight: FontWeight.w800,
                  color: OwnerFeaturePalette.text,
                ),
              ),
              const Spacer(),
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 5),
                decoration: BoxDecoration(
                  color: const Color(0xFFEDF6EF),
                  borderRadius: BorderRadius.circular(20),
                ),
                child: Row(
                  children: [
                    const Icon(
                      Icons.trending_up_rounded,
                      size: 14,
                      color: Color(0xFF3D7B53),
                    ),
                    const SizedBox(width: 4),
                    Text(
                      '8.4%',
                      style: GoogleFonts.dmSans(
                        fontSize: 10,
                        fontWeight: FontWeight.w700,
                        color: const Color(0xFF3D7B53),
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),

          const SizedBox(height: 22),

          SizedBox(
            height: 170,
            child: maxValue == 0
                ? Center(
                    child: Text(
                      'No payments were recorded in the last six months.',
                      textAlign: TextAlign.center,
                      style: GoogleFonts.dmSans(
                        fontSize: 11,
                        color: OwnerFeaturePalette.textMuted,
                      ),
                    ),
                  )
                : Row(
                    crossAxisAlignment: CrossAxisAlignment.end,
                    children: _monthlyRevenue.map((item) {
                      final value = _asInt(item['value']);
                      final ratio = value / maxValue;

                      return Expanded(
                        child: Padding(
                          padding: const EdgeInsets.symmetric(horizontal: 4),
                          child: Column(
                            mainAxisAlignment: MainAxisAlignment.end,
                            children: [
                              Expanded(
                                child: Align(
                                  alignment: Alignment.bottomCenter,
                                  child: FractionallySizedBox(
                                    heightFactor: ratio.clamp(0.0, 1.0),
                                    child: Container(
                                      width: double.infinity,
                                      constraints: const BoxConstraints(maxWidth: 30),
                                      decoration: BoxDecoration(
                                        color: AppTheme.teal,
                                        borderRadius: const BorderRadius.vertical(
                                          top: Radius.circular(8),
                                        ),
                                      ),
                                    ),
                                  ),
                                ),
                              ),
                              const SizedBox(height: 8),
                              Text(
                                item['month'].toString(),
                                style: GoogleFonts.dmSans(
                                  fontSize: 9,
                                  color: OwnerFeaturePalette.textMuted,
                                ),
                              ),
                            ],
                          ),
                        ),
                      );
                    }).toList(),
                  ),
          ),
        ],
      ),
    );
  }

  Widget _buildStudentGrowth() {
    final maxStudents = _studentGrowth
        .map((e) => _asInt(e['value']))
        .reduce((a, b) => a > b ? a : b);

    return Container(
      padding: const EdgeInsets.all(17),
      decoration: BoxDecoration(
        color: OwnerFeaturePalette.surface,
        borderRadius: BorderRadius.circular(22),
        border: Border.all(color: OwnerFeaturePalette.border),
      ),
      child: Column(
        children: [
          Row(
            children: [
              Expanded(
                child: _growthInfo(
                  label: 'Current Residents',
                  value: '$_totalStudents',
                  color: AppTheme.teal,
                ),
              ),
              Container(
                width: 1,
                height: 42,
                color: OwnerFeaturePalette.border,
              ),
              Expanded(
                child: _growthInfo(
                  label: 'New Admissions',
                  value: '+$_newAdmissions',
                  color: const Color(0xFF3D7B53),
                ),
              ),
            ],
          ),

          const SizedBox(height: 20),

          ..._studentGrowth.map((item) {
            final value = _asInt(item['value']);
            final ratio = maxStudents == 0 ? 0.0 : value / maxStudents;

            return Padding(
              padding: const EdgeInsets.only(bottom: 11),
              child: Row(
                children: [
                  SizedBox(
                    width: 32,
                    child: Text(
                      item['month'].toString(),
                      style: GoogleFonts.dmSans(
                        fontSize: 10,
                        color: OwnerFeaturePalette.textMuted,
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(20),
                      child: LinearProgressIndicator(
                        value: ratio,
                        minHeight: 8,
                        backgroundColor: AppTheme.teal.withOpacity(0.07),
                        valueColor: const AlwaysStoppedAnimation<Color>(
                          AppTheme.teal,
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 10),
                  SizedBox(
                    width: 25,
                    child: Text(
                      '$value',
                      textAlign: TextAlign.right,
                      style: GoogleFonts.dmSans(
                        fontSize: 11,
                        fontWeight: FontWeight.w700,
                        color: OwnerFeaturePalette.text,
                      ),
                    ),
                  ),
                ],
              ),
            );
          }),
        ],
      ),
    );
  }

  Widget _growthInfo({
    required String label,
    required String value,
    required Color color,
  }) {
    return Column(
      children: [
        Text(
          value,
          style: GoogleFonts.dmSans(
            fontSize: 20,
            fontWeight: FontWeight.w800,
            color: color,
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

  Widget _buildFeeCollectionCard() {
    final total = _feesCollected + _feesPending;
    final collectedRatio = total == 0 ? 0.0 : _feesCollected / total;

    return Container(
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: OwnerFeaturePalette.surface,
        borderRadius: BorderRadius.circular(22),
        border: Border.all(color: OwnerFeaturePalette.border),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Expanded(
                child: _feeInfo(
                  title: 'Collected',
                  amount: _feesCollected,
                  color: const Color(0xFF3D7B53),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: _feeInfo(
                  title: 'Pending',
                  amount: _feesPending,
                  color: const Color(0xFFC07421),
                ),
              ),
            ],
          ),

          const SizedBox(height: 20),

          Row(
            children: [
              Text(
                '${(collectedRatio * 100).round()}% collected',
                style: GoogleFonts.dmSans(
                  fontSize: 10,
                  fontWeight: FontWeight.w700,
                  color: OwnerFeaturePalette.text,
                ),
              ),
              const Spacer(),
              Text(
                'PKR ${_formatAmount(total)} total',
                style: GoogleFonts.dmSans(
                  fontSize: 10,
                  color: OwnerFeaturePalette.textMuted,
                ),
              ),
            ],
          ),

          const SizedBox(height: 9),

          ClipRRect(
            borderRadius: BorderRadius.circular(20),
            child: LinearProgressIndicator(
              value: collectedRatio,
              minHeight: 10,
              backgroundColor: const Color(0xFFC07421).withOpacity(0.10),
              valueColor: const AlwaysStoppedAnimation<Color>(
                Color(0xFF3D7B53),
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _feeInfo({
    required String title,
    required int amount,
    required Color color,
  }) {
    return Container(
      padding: const EdgeInsets.all(13),
      decoration: BoxDecoration(
        color: color.withOpacity(0.07),
        borderRadius: BorderRadius.circular(16),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(
            title == 'Collected'
                ? Icons.check_circle_outline_rounded
                : Icons.schedule_rounded,
            size: 18,
            color: color,
          ),
          const SizedBox(height: 9),
          Text(
            'PKR ${_formatAmount(amount)}',
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: GoogleFonts.dmSans(
              fontSize: 14,
              fontWeight: FontWeight.w800,
              color: OwnerFeaturePalette.text,
            ),
          ),
          const SizedBox(height: 2),
          Text(
            title,
            style: GoogleFonts.dmSans(
              fontSize: 10,
              color: color,
              fontWeight: FontWeight.w600,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildComplaintCard() {
    final openCount = _complaints
        .where((item) {
          final status = item['status']?.toString().toLowerCase();
          return status == 'open' || status == 'in_progress';
        })
        .length;
    final resolvedCount = _complaints
        .where((item) {
          final status = item['status']?.toString().toLowerCase();
          return status == 'resolved' || status == 'closed';
        })
        .length;

    return Container(
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: OwnerFeaturePalette.surface,
        borderRadius: BorderRadius.circular(22),
        border: Border.all(color: OwnerFeaturePalette.border),
      ),
      child: Column(
        children: [
          Row(
            children: [
              Container(
                width: 70,
                height: 70,
                decoration: BoxDecoration(
                  color: AppTheme.teal.withOpacity(0.06),
                  shape: BoxShape.circle,
                ),
                child: Center(
                  child: Column(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      Text(
                        '${_complaints.length}',
                        style: GoogleFonts.dmSans(
                          fontSize: 18,
                          fontWeight: FontWeight.w800,
                          color: OwnerFeaturePalette.text,
                        ),
                      ),
                      Text(
                        'total',
                        style: GoogleFonts.dmSans(
                          fontSize: 9,
                          color: OwnerFeaturePalette.textMuted,
                        ),
                      ),
                    ],
                  ),
                ),
              ),

              const SizedBox(width: 16),

              Expanded(
                child: Column(
                  children: [
                    _complaintStatusRow(
                      label: 'Open / in progress',
                      value: openCount,
                      color: const Color(0xFFC07421),
                    ),
                    _complaintStatusRow(
                      label: 'Resolved',
                      value: resolvedCount,
                      color: const Color(0xFF3D7B53),
                    ),
                    _complaintStatusRow(
                      label: 'All complaints',
                      value: _complaints.length,
                      color: AppTheme.teal,
                    ),
                  ],
                ),
              ),
            ],
          ),
          if (_complaints.isNotEmpty) ...[
            const SizedBox(height: 16),
            Divider(height: 1, color: OwnerFeaturePalette.border),
            const SizedBox(height: 10),
            ..._complaints.take(4).map(_complaintPreview),
            const SizedBox(height: 4),
            TextButton.icon(
              onPressed: _showAllComplaints,
              icon: const Icon(Icons.visibility_outlined, size: 17),
              label: Text(
                'View all complaints',
                style: GoogleFonts.dmSans(
                  fontSize: 11,
                  fontWeight: FontWeight.w700,
                ),
              ),
            ),
          ] else ...[
            const SizedBox(height: 12),
            Text(
              'No complaints have been submitted for this hostel.',
              style: GoogleFonts.dmSans(
                fontSize: 11,
                color: OwnerFeaturePalette.textMuted,
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _complaintStatusRow({
    required String label,
    required int value,
    required Color color,
  }) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 5),
      child: Row(
        children: [
          Container(
            width: 8,
            height: 8,
            decoration: BoxDecoration(color: color, shape: BoxShape.circle),
          ),
          const SizedBox(width: 8),
          Expanded(
            child: Text(
              label,
              style: GoogleFonts.dmSans(
                fontSize: 11,
                color: OwnerFeaturePalette.textMuted,
              ),
            ),
          ),
          Text(
            '$value',
            style: GoogleFonts.dmSans(
              fontSize: 11,
              fontWeight: FontWeight.w700,
              color: OwnerFeaturePalette.text,
            ),
          ),
        ],
      ),
    );
  }

  Widget _complaintPreview(Map<String, dynamic> complaint) {
    final rawStatus = complaint['status']?.toString().toLowerCase() ?? 'open';
    final isResolved = rawStatus == 'resolved' || rawStatus == 'closed';
    final statusLabel = isResolved ? 'Resolved' : rawStatus == 'in_progress' ? 'In progress' : 'Open';
    final statusColor = isResolved ? const Color(0xFF3D7B53) : const Color(0xFFC07421);
    final floor = complaint['floor_label']?.toString().trim();
    final room = complaint['room_number']?.toString().trim();
    final bed = complaint['bed_number']?.toString().trim();
    final location = [
      if (floor != null && floor.isNotEmpty) floor,
      if (room != null && room.isNotEmpty) 'Room $room',
      if (bed != null && bed.isNotEmpty) 'Bed $bed',
    ].join(' · ');

    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 11),
      child: Row(
        children: [
          Icon(
            isResolved ? Icons.check_circle_rounded : Icons.error_outline_rounded,
            color: statusColor,
            size: 21,
          ),
          const SizedBox(width: 8),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  complaint['category']?.toString() ?? 'Complaint',
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.dmSans(
                    fontSize: 16,
                    fontWeight: FontWeight.w700,
                    color: OwnerFeaturePalette.text,
                  ),
                ),
                Text(
                  '${complaint['student_name']?.toString() ?? 'Resident'}${location.isEmpty ? '' : ' · $location'}',
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.dmSans(
                    fontSize: 12,
                    color: OwnerFeaturePalette.textMuted,
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(width: 8),
          Text(
            statusLabel,
            style: GoogleFonts.dmSans(
              fontSize: 12,
              fontWeight: FontWeight.w700,
              color: statusColor,
            ),
          ),
        ],
      ),
    );
  }

  void _showAllComplaints() {
    showModalBottomSheet(
      context: context,
      isScrollControlled: true,
      backgroundColor: Colors.transparent,
      builder: (sheetContext) => SafeArea(
        top: false,
        child: Container(
          height: MediaQuery.of(sheetContext).size.height * 0.76,
          margin: const EdgeInsets.all(12),
          padding: const EdgeInsets.fromLTRB(18, 12, 18, 18),
          decoration: BoxDecoration(
            color: OwnerFeaturePalette.surfaceStrong,
            borderRadius: BorderRadius.circular(26),
          ),
          child: Column(
            children: [
              Container(
                width: 42,
                height: 4,
                decoration: BoxDecoration(
                  color: OwnerFeaturePalette.border,
                  borderRadius: BorderRadius.circular(3),
                ),
              ),
              const SizedBox(height: 16),
              Row(
                children: [
                  const Icon(Icons.assignment_late_outlined, color: AppTheme.teal),
                  const SizedBox(width: 9),
                  Text(
                    'All complaints',
                    style: GoogleFonts.dmSans(
                      fontSize: 20,
                      fontWeight: FontWeight.w700,
                      color: OwnerFeaturePalette.text,
                    ),
                  ),
                  const Spacer(),
                  Text(
                    '${_complaints.length}',
                    style: GoogleFonts.dmSans(
                      fontSize: 12,
                      fontWeight: FontWeight.w700,
                      color: OwnerFeaturePalette.textMuted,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 12),
              Expanded(
                child: ListView.separated(
                  itemCount: _complaints.length,
                  separatorBuilder: (_, __) => Divider(
                    height: 1,
                    color: OwnerFeaturePalette.border,
                  ),
                  itemBuilder: (_, index) => _complaintPreview(_complaints[index]),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildRoomPerformance() {
    return Container(
      decoration: BoxDecoration(
        color: OwnerFeaturePalette.surface,
        borderRadius: BorderRadius.circular(22),
        border: Border.all(color: OwnerFeaturePalette.border),
      ),
      child: _roomPerformance.isEmpty
          ? Padding(
              padding: const EdgeInsets.all(18),
              child: Text(
                'No rooms have been added yet.',
                style: GoogleFonts.dmSans(
                  fontSize: 11,
                  color: OwnerFeaturePalette.textMuted,
                ),
              ),
            )
          : Column(
        children: List.generate(_roomPerformance.length, (index) {
          final item = _roomPerformance[index];
          final capacity = _asInt(item['capacity']);
          final occupied = _asInt(item['occupied']);
          final occupancy = capacity <= 0
              ? 0.0
              : (occupied / capacity).clamp(0.0, 1.0);
          final revenue = _asInt(item['monthly_rent']) * occupied;
          final roomLabel = [
            item['floor_label']?.toString(),
            item['room_number']?.toString(),
          ].whereType<String>().where((value) => value.trim().isNotEmpty).join(' · ');

          return Column(
            children: [
              Padding(
                padding: const EdgeInsets.all(14),
                child: Row(
                  children: [
                    Container(
                      width: 42,
                      height: 42,
                      decoration: BoxDecoration(
                        color: AppTheme.teal.withOpacity(0.07),
                        borderRadius: BorderRadius.circular(13),
                      ),
                      child: Icon(
                        Icons.meeting_room_rounded,
                        color: AppTheme.teal,
                        size: 20,
                      ),
                    ),

                    const SizedBox(width: 12),

                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            roomLabel.isEmpty ? 'Room' : roomLabel,
                            style: GoogleFonts.dmSans(
                              fontSize: 13,
                              fontWeight: FontWeight.w700,
                              color: OwnerFeaturePalette.text,
                            ),
                          ),
                          const SizedBox(height: 5),
                          ClipRRect(
                            borderRadius: BorderRadius.circular(20),
                            child: LinearProgressIndicator(
                              value: occupancy,
                              minHeight: 6,
                              backgroundColor: AppTheme.teal.withOpacity(0.07),
                              valueColor: const AlwaysStoppedAnimation<Color>(
                                AppTheme.teal,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),

                    const SizedBox(width: 12),

                    Column(
                      crossAxisAlignment: CrossAxisAlignment.end,
                      children: [
                        Text(
                          '${(occupancy * 100).round()}%',
                          style: GoogleFonts.dmSans(
                            fontSize: 11,
                            fontWeight: FontWeight.w700,
                            color: AppTheme.teal,
                          ),
                        ),
                        const SizedBox(height: 2),
                        Text(
                          formatPkr(revenue),
                          style: GoogleFonts.dmSans(
                            fontSize: 9,
                            color: OwnerFeaturePalette.textMuted,
                          ),
                        ),
                      ],
                    ),
                  ],
                ),
              ),

              if (index < _roomPerformance.length - 1)
                Divider(
                  height: 1,
                  thickness: 0.6,
                  color: OwnerFeaturePalette.border,
                ),
            ],
          );
        }),
      ),
    );
  }

  Future<void> _exportPdf() async {
    final pdf = pw.Document();
    final currency = formatPkr;
    // 10.30: the PDF carries every section shown on the Reports page.
    final reportRows = <List<String>>[
      ['Registered residents', '$_totalStudents'],
      ['New admissions', '$_newAdmissions'],
      ['Occupied beds', '$_occupiedBeds / $_totalBeds'],
      ['Available beds', '${(_totalBeds - _occupiedBeds).clamp(0, 1 << 30)}'],
      ['Occupancy', '$_occupancyPercent%'],
      ['Revenue (period)', currency(_monthlyRevenueAmount)],
      ['Fees collected', currency(_feesCollected)],
      ['Fees pending', currency(_feesPending)],
      ["Today's attendance", '$_attendancePercentage% ($_attendanceScanned of $_attendanceResidents residents)'],
      ['Complaints', '${_complaints.length}'],
    ];
    String status(Map<String, dynamic> c) => (c['status']?.toString() ?? 'open');
    final complaintCounts = <String, int>{};
    for (final c in _complaints) {
      complaintCounts[status(c)] = (complaintCounts[status(c)] ?? 0) + 1;
    }
    pw.Widget heading(String text) => pw.Padding(
          padding: const pw.EdgeInsets.only(top: 16, bottom: 6),
          child: pw.Text(text, style: pw.TextStyle(fontSize: 14, fontWeight: pw.FontWeight.bold)),
        );

    pdf.addPage(
      pw.MultiPage(
        build: (_) => [
          pw.Text(
            'StayBuddy Owner Report',
            style: pw.TextStyle(fontSize: 22, fontWeight: pw.FontWeight.bold),
          ),
          pw.SizedBox(height: 5),
          pw.Text('${widget.hostelName} · $_selectedRange'),
          pw.SizedBox(height: 16),
          pw.Text('Summary', style: pw.TextStyle(fontWeight: pw.FontWeight.bold)),
          pw.SizedBox(height: 6),
          pw.Table.fromTextArray(
            headers: const ['Metric', 'Value'],
            data: reportRows,
          ),
          heading('Revenue trend'),
          if (_monthlyRevenue.isEmpty)
            pw.Text('No revenue recorded in this period.')
          else
            pw.Table.fromTextArray(
              headers: const ['Period', 'Revenue'],
              data: _monthlyRevenue.map((e) => ['${e['month'] ?? ''}', currency(_asInt(e['value']))]).toList(),
            ),
          heading('Resident growth'),
          if (_studentGrowth.isEmpty)
            pw.Text('No admissions in this period.')
          else
            pw.Table.fromTextArray(
              headers: const ['Month', 'Admissions'],
              data: _studentGrowth.map((e) => ['${e['month'] ?? ''}', '${_asInt(e['value'])}']).toList(),
            ),
          heading('Fee collection'),
          pw.Table.fromTextArray(
            headers: const ['Collected', 'Pending', 'Collected share'],
            data: [
              [
                currency(_feesCollected),
                currency(_feesPending),
                '${(_feesCollected + _feesPending) == 0 ? 0 : (_feesCollected * 100 / (_feesCollected + _feesPending)).round()}%',
              ],
            ],
          ),
          heading('Room performance'),
          if (_roomPerformance.isEmpty)
            pw.Text('No rooms found.')
          else
            pw.Table.fromTextArray(
              headers: const ['Floor', 'Room', 'Occupied / capacity', 'Monthly rent', 'Revenue'],
              data: _roomPerformance.map((item) {
                final occupied = _asInt(item['occupied']);
                return [
                  item['floor_label']?.toString() ?? '—',
                  item['room_number']?.toString() ?? '—',
                  '$occupied / ${_asInt(item['capacity'])}',
                  currency(_asInt(item['monthly_rent'])),
                  currency(_asInt(item['monthly_rent']) * occupied),
                ];
              }).toList(),
            ),
          heading('Complaints'),
          if (_complaints.isEmpty)
            pw.Text('No complaints in this period.')
          else ...[
            pw.Text(complaintCounts.entries.map((e) => '${e.key}: ${e.value}').join('   ·   ')),
            pw.SizedBox(height: 6),
            pw.Table.fromTextArray(
              headers: const ['Resident', 'Category', 'Status', 'Room', 'Submitted'],
              data: _complaints.map((c) => [
                    c['student_name']?.toString() ?? '',
                    c['category']?.toString() ?? 'Complaint',
                    status(c),
                    '${c['floor_label'] ?? ''} ${c['room_number'] ?? ''}'.trim(),
                    (c['created_at']?.toString() ?? '').split('T').first,
                  ]).toList(),
            ),
          ],
          heading('Registered residents'),
          if (_registeredStudents.isEmpty)
            pw.Text('No registered residents found.')
          else
            pw.Table.fromTextArray(
              headers: const ['Resident', 'Floor', 'Room', 'Bed', 'Fee status'],
              data: _registeredStudents.map((student) {
                final remaining = _asAmount(student['remaining_fee']);
                return [
                  student['name']?.toString() ?? 'Resident',
                  student['floor_label']?.toString() ?? '—',
                  student['room_number']?.toString() ?? '—',
                  student['bed_number']?.toString() ?? '—',
                  remaining <= 0 ? 'Paid' : 'Due ${currency(remaining)}',
                ];
              }).toList(),
            ),
        ],
      ),
    );
    await Printing.sharePdf(
      bytes: await pdf.save(),
      filename: 'staybuddy-owner-report-${DateTime.now().toIso8601String().split('T').first}.pdf',
    );
  }

  Future<void> _exportExcel() async {
    final rows = <List<dynamic>>[
      ['StayBuddy Owner Report', widget.hostelName, _selectedRange],
      [],
      ['Summary metric', 'Value'],
      ['Registered residents', _totalStudents],
      ['Occupied beds', _occupiedBeds],
      ['Total beds', _totalBeds],
      ['Fees collected (PKR)', _feesCollected],
      ['Fees pending (PKR)', _feesPending],
      ['New admissions', _newAdmissions],
      ['Occupancy (%)', _occupancyPercent],
      ['Revenue in period (PKR)', _monthlyRevenueAmount],
      ["Today's attendance (%)", _attendancePercentage],
      [],
      ['Revenue trend'],
      ['Period', 'Revenue (PKR)'],
      ..._monthlyRevenue.map((e) => ['${e['month'] ?? ''}', _asInt(e['value'])]),
      [],
      ['Resident growth'],
      ['Month', 'Admissions'],
      ..._studentGrowth.map((e) => ['${e['month'] ?? ''}', _asInt(e['value'])]),
      [],
      ['Room performance'],
      ['Floor', 'Room', 'Occupied', 'Capacity', 'Monthly rent (PKR)', 'Revenue (PKR)'],
      ..._roomPerformance.map((item) => [
            item['floor_label']?.toString() ?? '',
            item['room_number']?.toString() ?? '',
            _asInt(item['occupied']),
            _asInt(item['capacity']),
            _asInt(item['monthly_rent']),
            _asInt(item['monthly_rent']) * _asInt(item['occupied']),
          ]),
      [],
      ['Residents'],
      ['Name', 'Floor', 'Room', 'Bed', 'Fee due (PKR)'],
      ..._registeredStudents.map(
        (student) => [
          student['name']?.toString() ?? 'Resident',
          student['floor_label']?.toString() ?? '',
          student['room_number']?.toString() ?? '',
          student['bed_number']?.toString() ?? '',
          _asAmount(student['remaining_fee']).toStringAsFixed(0),
        ],
      ),
      [],
      ['Complaints'],
      ['Resident', 'Category', 'Status', 'Floor', 'Room', 'Bed', 'Submitted'],
      ..._complaints.map(
        (complaint) => [
          complaint['student_name']?.toString() ?? '',
          complaint['category']?.toString() ?? 'Complaint',
          complaint['status']?.toString() ?? 'open',
          complaint['floor_label']?.toString() ?? '',
          complaint['room_number']?.toString() ?? '',
          complaint['bed_number']?.toString() ?? '',
          complaint['created_at']?.toString() ?? '',
        ],
      ),
    ];
    final csv = const ListToCsvConverter().convert(rows);
    await saveBytes(
      Uint8List.fromList(utf8.encode(csv)),
      'staybuddy-owner-report-${DateTime.now().toIso8601String().split('T').first}.csv',
      'text/csv;charset=utf-8',
    );
    _showTemporary('Excel-compatible report downloaded.');
  }

  num _asAmount(dynamic value) => num.tryParse('${value ?? 0}') ?? 0;

  void _showExportSheet() {
    showModalBottomSheet(
      context: context,
      backgroundColor: Colors.transparent,
      builder: (_) {
        return SafeArea(
          top: false,
          child: Container(
            margin: const EdgeInsets.all(12),
            padding: const EdgeInsets.fromLTRB(18, 12, 18, 18),
            decoration: BoxDecoration(
              color: OwnerFeaturePalette.surfaceStrong,
              borderRadius: BorderRadius.circular(26),
            ),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Container(
                  width: 42,
                  height: 4,
                  margin: const EdgeInsets.only(bottom: 16),
                  decoration: BoxDecoration(
                    color: OwnerFeaturePalette.border,
                    borderRadius: BorderRadius.circular(3),
                  ),
                ),

                _exportMenuTile(
                  icon: Icons.picture_as_pdf_outlined,
                  title: 'Download PDF',
                  subtitle: 'Save the full analytics report',
                  onTap: () {
                    Navigator.pop(context);
                    _exportPdf();
                  },
                ),

                _exportMenuTile(
                  icon: Icons.table_chart_outlined,
                  title: 'Export Excel',
                  subtitle: 'Download the full structured report',
                  onTap: () {
                    Navigator.pop(context);
                    _exportExcel();
                  },
                ),
              ],
            ),
          ),
        );
      },
    );
  }

  Widget _exportMenuTile({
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
          color: AppTheme.teal.withOpacity(0.07),
          borderRadius: BorderRadius.circular(12),
        ),
        child: Icon(icon, color: AppTheme.teal, size: 20),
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

  String _formatAmount(int amount) {
    final value = amount.toString();
    final buffer = StringBuffer();

    for (int i = 0; i < value.length; i++) {
      final remaining = value.length - i;

      buffer.write(value[i]);

      if (remaining > 1 && remaining % 3 == 1) {
        buffer.write(',');
      }
    }

    return buffer.toString();
  }

  String _compactAmount(int amount) {
    if (amount >= 1000000) {
      return '${(amount / 1000000).toStringAsFixed(1)}M';
    }

    if (amount >= 1000) {
      return '${(amount / 1000).toStringAsFixed(amount % 1000 == 0 ? 0 : 1)}K';
    }

    return amount.toString();
  }

  void _showTemporary(String message) {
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
            style: GoogleFonts.dmSans(color: Colors.white),
          ),
        ),
      );
  }
}

class _ReportStat {
  final String title;
  final String value;
  final String subtitle;
  final IconData icon;
  final Color color;
  final Color background;

  const _ReportStat({
    required this.title,
    required this.value,
    required this.subtitle,
    required this.icon,
    required this.color,
    required this.background,
  });
}
