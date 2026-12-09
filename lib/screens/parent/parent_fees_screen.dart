import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:video_player/video_player.dart';
import '../../widgets/static_background.dart';
import '../../api.dart';
import '../../utils/currency.dart';
import '../../widgets/date_month_slider.dart';

class ParentFeesScreen extends StatefulWidget {
  const ParentFeesScreen({super.key});

  @override
  State<ParentFeesScreen> createState() => _ParentFeesScreenState();
}

class _ParentFeesScreenState extends State<ParentFeesScreen> {
  late VideoPlayerController _videoController;
  Map<String, dynamic> _child = const {};
  List<Map<String, dynamic>> _invoices = const [];
  // Round 18: day-wise slider; filters invoices by the day they were issued.
  DateTime _sliderMonth = DateTime(DateTime.now().year, DateTime.now().month);
  int? _sliderDay;
  bool _sliderSet = false;
  DateTime? _issued(Map<String, dynamic> invoice) =>
      DateTime.tryParse(invoice['created_at']?.toString() ?? '')?.toLocal();
  List<Map<String, dynamic>> get _shownInvoices =>
      _invoices.where((invoice) => DateMonthSlider.matches(_issued(invoice), _sliderMonth, _sliderDay)).toList();

  static const Color background = Color(0xFF063E40);
  static const Color darkTeal = Color(0xFF074F51);
  static const Color teal = Color(0xFF0A6B6E);
  static const Color mint = Color(0xFF5DCAA5);
  static const Color green = Color(0xFF35EE96);
  static const Color warning = Color(0xFF61CAA8);

  @override
  void initState() {
    super.initState();
    _loadFees();

    _videoController = VideoPlayerController.asset(
      'assets/images/background.mp4',
    ); // background video replaced by a static image
  }

  Future<void> _loadFees() async {
    try {
      final children = await Api().getParentChildren();
      if (children.isEmpty || children.first is! Map) return;
      final child = Map<String, dynamic>.from(children.first as Map);
      final studentId = int.tryParse(child['id']?.toString() ?? '');
      if (studentId == null) return;
      final invoices = await Api().getParentChildFeeInvoices(studentId);
      if (!mounted) return;
      setState(() {
        _child = child;
        _invoices = invoices.whereType<Map>().map((item) => Map<String, dynamic>.from(item)).toList();
        // Start on the month of the latest invoice so it is visible.
        if (!_sliderSet && _invoices.isNotEmpty) {
          final latest = _issued(_invoices.first);
          if (latest != null) _sliderMonth = DateTime(latest.year, latest.month);
          _sliderSet = true;
        }
      });
    } catch (_) {}
  }

  double _amount(dynamic value) => double.tryParse(value?.toString() ?? '') ?? 0;
  String _money(dynamic value) => formatPkr(value);
  String _month(dynamic value) { final date = DateTime.tryParse(value?.toString() ?? '')?.toLocal(); const names = ['January','February','March','April','May','June','July','August','September','October','November','December']; return date == null ? 'Not issued' : '${names[date.month - 1]} ${date.year}'; }
  String _date(dynamic value) { final date = DateTime.tryParse(value?.toString() ?? '')?.toLocal(); return date == null ? 'Date unavailable' : '${date.day.toString().padLeft(2, '0')} ${_month(value).split(' ').first} ${date.year}'; }
  String _fullDateTime(dynamic value) {
    final raw = value?.toString() ?? '';
    final date = DateTime.tryParse(raw)?.toLocal();
    if (date == null) return 'Date and time unavailable';
    const days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
    const months = ['January','February','March','April','May','June','July','August','September','October','November','December'];
    final dateLabel = '${days[date.weekday - 1]}, ${date.day.toString().padLeft(2, '0')} ${months[date.month - 1]} ${date.year}';
    // Cash payments store a calendar date only, so never invent a payment time.
    if (RegExp(r'^\d{4}-\d{2}-\d{2}$').hasMatch(raw)) return '$dateLabel • Time not recorded';
    final hour = date.hour % 12 == 0 ? 12 : date.hour % 12;
    final suffix = date.hour >= 12 ? 'PM' : 'AM';
    return '$dateLabel • $hour:${date.minute.toString().padLeft(2, '0')} $suffix';
  }
  Map<String, dynamic>? get _currentInvoice => _shownInvoices.isEmpty ? null : _shownInvoices.first;
  double get _totalInvoiced => _invoices.fold(0, (sum, invoice) => sum + _amount(invoice['amount']));
  double get _totalPaid => _invoices.fold(0, (sum, invoice) => sum + _amount(invoice['paid_amount']));
  double get _totalOutstanding => _invoices.fold(0, (sum, invoice) => sum + _amount(invoice['remaining_amount']));
  bool _isLatePaid(Map<String, dynamic> invoice) => invoice['paid_late'] == true || invoice['paid_late']?.toString().toLowerCase() == 'true';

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
                            _buildFeeSummary(),

                            const SizedBox(height: 20),

                            DateMonthSlider(
                              month: _sliderMonth,
                              day: _sliderDay,
                              helpText: 'Choose an invoice date',
                              // Round 19: rent is monthly, so no day strip.
                              showDays: false,
                              markedDays: {
                                for (final invoice in _invoices)
                                  if (DateMonthSlider.matches(_issued(invoice), _sliderMonth, null)) _issued(invoice)!.day,
                              },
                              onChanged: (month, day) => setState(() {
                                _sliderMonth = month;
                                _sliderDay = day;
                              }),
                            ),

                            const SizedBox(height: 20),

                            _sectionTitle(
                              'Latest Rent Invoice',
                              'Most recently issued hostel rent',
                            ),

                            const SizedBox(height: 12),

                            _buildCurrentFeeCard(),

                            const SizedBox(height: 20),

                            _sectionTitle(
                              'Rent History',
                              'All issued rent months and recorded payments',
                            ),

                            const SizedBox(height: 12),

                            _paymentHistoryCard(),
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
              'Rent',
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
              Icons.account_balance_wallet_outlined,
              color: mint,
              size: 21,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildFeeSummary() {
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
            color: teal.withOpacity(.13),
            blurRadius: 25,
            spreadRadius: 1,
          ),
        ],
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            _child['name']?.toString() ?? 'Linked resident',
            style: GoogleFonts.dmSans(
              color: Colors.white,
              fontSize: 22,
              fontWeight: FontWeight.w800,
            ),
          ),

          const SizedBox(height: 3),

          Text(
            _currentInvoice?['hostel_name']?.toString() ?? 'Hostel rent record',
            style: GoogleFonts.dmSans(
              color: Colors.white60,
              fontSize: 12,
            ),
          ),

          const SizedBox(height: 18),

          Wrap(
            spacing: 12,
            runSpacing: 12,
            children: [
              _summaryBox(
                title: 'Total rent billed',
                value: _money(_totalInvoiced),
                icon: Icons.payments_outlined,
              ),
              _summaryBox(
                title: 'Total spent on rent',
                value: _money(_totalPaid),
                icon: Icons.check_circle_outline,
                valueColor: green,
              ),
              _summaryBox(
                title: 'Still due',
                value: _money(_totalOutstanding),
                icon: Icons.pending_actions_outlined,
                valueColor: green,
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _summaryBox({
    required String title,
    required String value,
    required IconData icon,
    Color valueColor = Colors.white,
  }) {
    return Container(
      width: 160,
      padding: const EdgeInsets.all(13),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(.12),
        borderRadius: BorderRadius.circular(17),
        border: Border.all(
          color: Colors.white.withOpacity(.06),
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(
            icon,
            color: mint,
            size: 20,
          ),
          const SizedBox(height: 9),
          Text(
            title,
            softWrap: true,
            style: GoogleFonts.dmSans(
              color: Colors.white.withOpacity(0.45),
              fontSize: 11,
            ),
          ),
          const SizedBox(height: 3),
          Text(
            value,
            softWrap: true,
            style: GoogleFonts.dmSans(
              color: valueColor,
              fontSize: 16,
              fontWeight: FontWeight.w800,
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

  Widget _buildCurrentFeeCard() {
    final invoice = _currentInvoice;
    if (invoice == null) return _glassCard(child: Text(_invoices.isEmpty ? 'No rent invoice has been issued for this resident yet.' : 'No rent invoice was issued on the chosen date.', style: GoogleFonts.dmSans(color: Colors.white60, fontSize: 12)));
    final paid = _amount(invoice['paid_amount']);
    final remaining = _amount(invoice['remaining_amount']);
    final settled = remaining <= 0 && paid > 0;
    final paidLate = settled && _isLatePaid(invoice);
    return _glassCard(
      child: Column(
        children: [
          _FeeDetailRow(
            icon: Icons.calendar_month_outlined,
            label: 'Month',
            value: _month(invoice['billing_month']),
          ),

          _FeeDetailRow(
            icon: Icons.payments_outlined,
            label: 'Rent billed',
            value: _money(invoice['amount']),
          ),

          _FeeDetailRow(
            icon: Icons.check_circle_outline,
            label: 'Amount paid',
            value: _money(paid),
          ),

          _FeeDetailRow(
            icon: Icons.pending_actions_outlined,
            label: 'Outstanding',
            value: _money(remaining),
          ),

          _FeeDetailRow(
            icon: Icons.event_available_outlined,
            label: 'Due Date',
            value: _fullDateTime(invoice['due_date']),
          ),

          const SizedBox(height: 14),

          Container(
            width: double.infinity,
            padding: const EdgeInsets.symmetric(
              horizontal: 14,
              vertical: 12,
            ),
            decoration: BoxDecoration(
              color: (settled && !paidLate ? green : warning).withOpacity(.10),
              borderRadius: BorderRadius.circular(16),
              border: Border.all(
                color: (settled && !paidLate ? green : warning).withOpacity(.22),
              ),
            ),
            child: Row(
              children: [
                Icon(
                  settled ? (paidLate ? Icons.schedule_rounded : Icons.verified_rounded) : Icons.info_outline_rounded,
                  color: settled && !paidLate ? green : warning,
                  size: 20,
                ),
                const SizedBox(width: 9),
                Expanded(
                  child: Text(
                    settled
                        ? (paidLate ? 'This rent was paid after the due date.' : 'This rent invoice was paid on time.')
                        : 'Payment is ${invoice['status']?.toString() ?? 'pending'} — ${_money(remaining)} remains.',
                    style: GoogleFonts.dmSans(
                      color: Colors.white,
                      fontSize: 12,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
                Text(
                  settled ? (paidLate ? 'PAID LATE' : 'PAID') : (invoice['status']?.toString().toUpperCase() ?? 'PENDING'),
                  style: GoogleFonts.dmSans(
                    color: settled && !paidLate ? green : warning,
                    fontSize: 11,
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

  Widget _paymentHistoryCard() {
    final shown = _shownInvoices;
    if (shown.isEmpty) return _glassCard(child: Text(_invoices.isEmpty ? 'No rent invoices have been issued yet.' : 'No rent invoices were issued on the chosen date.', style: GoogleFonts.dmSans(color: Colors.white60, fontSize: 12)));
    return _glassCard(
      child: Column(children: List.generate(shown.length, (index) {
        final invoice = shown[index];
        final paid = _amount(invoice['paid_amount']);
        final remaining = _amount(invoice['remaining_amount']);
        final isPaid = paid > 0 && remaining <= 0;
        final paidLate = isPaid && _isLatePaid(invoice);
        final status = isPaid ? (paidLate ? 'Paid late' : 'Paid') : invoice['status']?.toString() ?? 'Pending';
        return Column(children: [
          if (index > 0) _divider(),
          _paymentItem(
            month: _month(invoice['billing_month']),
            amount: 'Rent billed: ${_money(invoice['amount'])}\nAmount paid: ${_money(paid)}\nRemaining: ${_money(remaining)}',
            date: paid > 0 && invoice['last_paid_on'] != null
                ? 'Last payment: ${_fullDateTime(invoice['last_paid_on'])}'
                : 'Due: ${_fullDateTime(invoice['due_date'])}',
            status: status,
            statusColor: isPaid && !paidLate ? green : warning,
          ),
        ]);
      })),
    );
  }

  Widget _paymentItem({
    required String month,
    required String amount,
    required String date,
    required String status,
    required Color statusColor,
  }) {
    return Padding(
      padding: const EdgeInsets.symmetric(
        vertical: 13,
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Container(
            width: 42,
            height: 42,
            decoration: BoxDecoration(
              color: statusColor.withOpacity(.10),
              borderRadius: BorderRadius.circular(13),
            ),
            child: Icon(
              Icons.receipt_long_rounded,
              color: statusColor,
              size: 21,
            ),
          ),

          const SizedBox(width: 12),

          Expanded(
            child: Column(
              crossAxisAlignment:
                  CrossAxisAlignment.start,
              children: [
                Text(
                  month,
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 13,
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const SizedBox(height: 3),
                Text(
                  amount,
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 11,
                    height: 1.45,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                const SizedBox(height: 4),
                Text(
                  date,
                  style: GoogleFonts.dmSans(color: Colors.white38, fontSize: 11, height: 1.4),
                ),
              ],
            ),
          ),

          const SizedBox(width: 8),

          Column(
            crossAxisAlignment: CrossAxisAlignment.end,
            children: [
              Text(
                status,
                style: GoogleFonts.dmSans(
                  color: statusColor,
                  fontSize: 11,
                  fontWeight: FontWeight.w700,
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _divider() {
    return Divider(
      height: 1,
      color: Colors.white.withOpacity(.06),
    );
  }

  Widget _glassCard({
    required Widget child,
  }) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(16),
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

class _FeeDetailRow extends StatelessWidget {
  final IconData icon;
  final String label;
  final String value;

  const _FeeDetailRow({
    required this.icon,
    required this.label,
    required this.value,
  });

  @override
  Widget build(BuildContext context) {
    const mint = Color(0xFF85FFF2);

    return Container(
      padding: const EdgeInsets.symmetric(
        vertical: 13,
      ),
      decoration: BoxDecoration(
        border: Border(
          bottom: BorderSide(
            color: Colors.white.withOpacity(.06),
          ),
        ),
      ),
      child: Row(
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
            child: Text(
              label,
              style: GoogleFonts.dmSans(
                color: Colors.white54,
                fontSize: 12,
              ),
            ),
          ),

          const SizedBox(width: 10),

          Expanded(
            child: Text(
              value,
              textAlign: TextAlign.end,
              softWrap: true,
              style: GoogleFonts.dmSans(
                color: Colors.white,
                fontSize: 12,
                fontWeight: FontWeight.w700,
                height: 1.35,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
