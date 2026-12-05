import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:pdf/pdf.dart';
import 'package:pdf/widgets.dart' as pw;
import 'package:printing/printing.dart';

import '../api.dart';
import '../theme.dart';
import '../utils/currency.dart';
import '../widgets/responsive_shell.dart';
import '../widgets/video_background.dart';

class StudentHostelRentScreen extends StatefulWidget {
  const StudentHostelRentScreen({
    super.key,
    required this.hostelName,
    required this.onUploadReceipt,
  });

  final String hostelName;
  final Future<void> Function(Map<String, dynamic> invoice) onUploadReceipt;

  @override
  State<StudentHostelRentScreen> createState() =>
      _StudentHostelRentScreenState();
}

class _StudentHostelRentScreenState extends State<StudentHostelRentScreen> {
  static const _monthNames = <String>[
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

  DateTime _month = DateTime(DateTime.now().year, DateTime.now().month);
  /// One "By month" view: the chosen month's invoices, with every unpaid
  /// month (up to and including this month) shown inside it.
  Map<String, dynamic> _statement = const {};
  Map<String, dynamic> _unpaid = const {};
  bool _loading = true;
  bool _uploading = false;
  bool _exporting = false;
  int? _receiptExportingId;
  String? _error;

  @override
  void initState() {
    super.initState();
    _loadMonth();
  }

  Future<void> _loadMonth() async {
    if (mounted) {
      setState(() {
        _loading = true;
        _error = null;
      });
    }
    try {
      final start = DateTime(_month.year, _month.month);
      final end = DateTime(_month.year, _month.month + 1, 0);
      final results = await Future.wait([
        Api().getStudentFeeStatement(from: start, to: end),
        Api().getStudentFeeStatement(),
      ]);
      if (mounted) {
        setState(() {
          _statement = results[0];
          _unpaid = _unpaidOnly(results[1]);
        });
      }
    } catch (error) {
      if (mounted) {
        setState(() => _error = error
            .toString()
            .replaceFirst('Exception: ', ''));
      }
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  /// Keeps invoices that still have a balance and are billed for this month
  /// or earlier, oldest first, and recomputes the totals for them.
  Map<String, dynamic> _unpaidOnly(Map<String, dynamic> statement) {
    final now = DateTime.now();
    final thisMonth = DateTime(now.year, now.month);
    double amount(dynamic v) => double.tryParse('${v ?? 0}') ?? 0;
    final unpaid = (statement['invoices'] as List? ?? const [])
        .whereType<Map>()
        .map((item) => Map<String, dynamic>.from(item))
        .where((invoice) {
          final status = '${invoice['status']}'.toLowerCase();
          if (status == 'paid' || status == 'cancelled') return false;
          if (amount(invoice['remaining_amount'] ?? invoice['amount']) <= 0) return false;
          final billed = DateTime.tryParse('${invoice['billing_month']}');
          return billed == null || !DateTime(billed.year, billed.month).isAfter(thisMonth);
        })
        .toList()
      ..sort((a, b) => '${a['billing_month']}'.compareTo('${b['billing_month']}'));
    final total = unpaid.fold<double>(0, (sum, i) => sum + amount(i['amount']));
    final paid = unpaid.fold<double>(0, (sum, i) => sum + amount(i['paid_amount']));
    final remaining = unpaid.fold<double>(0, (sum, i) => sum + amount(i['remaining_amount'] ?? i['amount']));
    return {...statement, 'invoices': unpaid, 'totals': {'total': total, 'paid': paid, 'remaining': remaining}};
  }

  Future<void> _moveMonth(int delta) async {
    final next = DateTime(_month.year, _month.month + delta);
    final current = DateTime.now();
    if (next.isAfter(DateTime(current.year, current.month))) return;
    setState(() => _month = next);
    await _loadMonth();
  }

  Future<void> _chooseMonth() async {
    var visibleYear = _month.year;
    final picked = await showDialog<DateTime>(
      context: context,
      builder: (dialogContext) => StatefulBuilder(
        builder: (context, setDialogState) {
          final media = MediaQuery.of(context);
          final width = (media.size.width - 36).clamp(280.0, 360.0).toDouble();
          return Dialog(
            backgroundColor: const Color(0xFF064846),
            insetPadding: const EdgeInsets.symmetric(horizontal: 18, vertical: 24),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(24),
              side: BorderSide(color: AppTheme.tealMint.withOpacity(.3)),
            ),
            child: ConstrainedBox(
              constraints: BoxConstraints(maxWidth: width),
              child: Padding(
                padding: const EdgeInsets.fromLTRB(18, 16, 18, 14),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Row(
                      children: [
                        IconButton(
                          onPressed: visibleYear <= 2000
                              ? null
                              : () => setDialogState(() => visibleYear--),
                          icon: const Icon(Icons.chevron_left_rounded),
                          color: AppTheme.tealMint,
                        ),
                        Expanded(
                          child: Text(
                            '$visibleYear',
                            textAlign: TextAlign.center,
                            style: GoogleFonts.dmSans(
                              color: Colors.white,
                              fontSize: 20,
                              fontWeight: FontWeight.w800,
                            ),
                          ),
                        ),
                        IconButton(
                          onPressed: visibleYear >= DateTime.now().year
                              ? null
                              : () => setDialogState(() => visibleYear++),
                          icon: const Icon(Icons.chevron_right_rounded),
                          color: AppTheme.tealMint,
                        ),
                      ],
                    ),
                    const SizedBox(height: 8),
                    GridView.builder(
                      shrinkWrap: true,
                      physics: const NeverScrollableScrollPhysics(),
                      itemCount: 12,
                      gridDelegate:
                          const SliverGridDelegateWithFixedCrossAxisCount(
                        crossAxisCount: 3,
                        mainAxisSpacing: 8,
                        crossAxisSpacing: 8,
                        childAspectRatio: 1.7,
                      ),
                      itemBuilder: (context, index) {
                        final date = DateTime(visibleYear, index + 1);
                        final isFuture = date.isAfter(
                          DateTime(DateTime.now().year, DateTime.now().month),
                        );
                        final selected = date.year == _month.year &&
                            date.month == _month.month;
                        return Material(
                          color: selected
                              ? AppTheme.tealMint
                              : Colors.white.withOpacity(.06),
                          borderRadius: BorderRadius.circular(13),
                          child: InkWell(
                            borderRadius: BorderRadius.circular(13),
                            onTap: isFuture
                                ? null
                                : () => Navigator.pop(dialogContext, date),
                            child: Center(
                              child: Text(
                                _monthNames[index].substring(0, 3),
                                style: GoogleFonts.dmSans(
                                  color: isFuture
                                      ? Colors.white30
                                      : selected
                                          ? const Color(0xFF003B38)
                                          : Colors.white,
                                  fontWeight: FontWeight.w700,
                                  fontSize: 12,
                                ),
                              ),
                            ),
                          ),
                        );
                      },
                    ),
                    const SizedBox(height: 12),
                    Align(
                      alignment: Alignment.centerRight,
                      child: TextButton(
                        onPressed: () => Navigator.pop(dialogContext),
                        child: const Text('Cancel'),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          );
        },
      ),
    );
    if (picked == null || !mounted) return;
    setState(() => _month = DateTime(picked.year, picked.month));
    await _loadMonth();
  }

  Future<void> _downloadHistory() async {
    if (_exporting) return;
    setState(() => _exporting = true);
    try {
      // No date range means every rent invoice from the resident's first
      // assignment through the most recently issued invoice.
      final statement = await Api().getStudentFeeStatement();
      final invoices = (statement['invoices'] as List? ?? const [])
          .whereType<Map>()
          .map((row) => Map<String, dynamic>.from(row))
          .toList();
      final totals = Map<String, dynamic>.from(statement['totals'] as Map? ?? const {});
      final student = await AuthStore.getUser();
      final pdf = pw.Document();
      final amount = formatPkr;
      final invoiceRows = invoices.map((invoice) => <String>[
        _monthName(invoice['billing_month']) ?? 'Rent invoice',
        _fullDate(invoice['due_date']),
        amount(invoice['amount']),
        amount(invoice['paid_amount']),
        amount(invoice['remaining_amount']),
        _isPaidLate(invoice) ? 'Paid late' : _statusLabel('${invoice['status'] ?? 'pending'}'),
      ]).toList();
      final payments = <List<String>>[];
      for (final invoice in invoices) {
        final month = _monthName(invoice['billing_month']) ?? 'Rent invoice';
        for (final raw in invoice['payment_history'] as List? ?? const []) {
          if (raw is! Map) continue;
          final payment = Map<String, dynamic>.from(raw);
          payments.add([
            month,
            payment['method']?.toString() ?? 'Payment',
            amount(payment['amount']),
            payment['method']?.toString().toLowerCase() == 'cash'
                ? _fullDate(payment['paid_at'])
                : _fullDateTime(payment['paid_at']),
            _fullDateTime(payment['recorded_at']),
            payment['reference']?.toString().trim().isNotEmpty == true ? payment['reference'].toString() : 'N/A',
          ]);
        }
      }
      pdf.addPage(pw.MultiPage(pageFormat: PdfPageFormat.a4.landscape, build: (_) => [
        pw.Text('StayBuddy - Hostel Rent History', style: pw.TextStyle(fontSize: 22, fontWeight: pw.FontWeight.bold)),
        pw.SizedBox(height: 5),
        pw.Text('${widget.hostelName}  |  Student: ${student?['name'] ?? 'Student'}'),
        pw.Text('Generated: ${_fullDateTime(DateTime.now().toIso8601String())}'),
        pw.SizedBox(height: 18),
        pw.Text('Summary', style: pw.TextStyle(fontSize: 14, fontWeight: pw.FontWeight.bold)),
        pw.SizedBox(height: 6),
        pw.Table.fromTextArray(headers: const ['Total rent billed', 'Total paid / expenses', 'Balance due'], data: [[amount(totals['total']), amount(totals['paid']), amount(totals['remaining'])]]),
        pw.SizedBox(height: 17),
        pw.Text('Invoice history', style: pw.TextStyle(fontSize: 14, fontWeight: pw.FontWeight.bold)),
        pw.SizedBox(height: 6),
        if (invoiceRows.isEmpty) pw.Text('No rent invoices have been issued yet.') else pw.Table.fromTextArray(headers: const ['Rent month', 'Due date', 'Billed', 'Paid', 'Balance', 'Status'], data: invoiceRows),
        pw.SizedBox(height: 17),
        pw.Text('Payment history', style: pw.TextStyle(fontSize: 14, fontWeight: pw.FontWeight.bold)),
        pw.SizedBox(height: 6),
        if (payments.isEmpty) pw.Text('No rent payments have been recorded yet.') else pw.Table.fromTextArray(headers: const ['Rent month', 'Method', 'Amount', 'Paid on', 'Recorded at', 'Reference'], data: payments),
      ]));
      await Printing.sharePdf(bytes: await pdf.save(), filename: 'staybuddy-rent-history-${DateTime.now().toIso8601String().split('T').first}.pdf');
    } catch (error) {
      if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))));
    } finally {
      if (mounted) setState(() => _exporting = false);
    }
  }

  bool _isPaidLate(Map<String, dynamic> invoice) =>
      invoice['paid_late'] == true ||
      '${invoice['paid_late']}'.toLowerCase() == 'true';

  Future<void> _downloadInvoiceReceipt(Map<String, dynamic> invoice) async {
    final invoiceId = int.tryParse('${invoice['id'] ?? ''}');
    if (invoiceId == null || _receiptExportingId != null) return;
    setState(() => _receiptExportingId = invoiceId);
    try {
      final student = await AuthStore.getUser();
      final payments = (invoice['payment_history'] as List? ?? const [])
          .whereType<Map>()
          .map((row) => Map<String, dynamic>.from(row))
          .toList();
      final pdf = pw.Document();
      final money = formatPkr;
      final rows = payments.map((payment) {
        final method = payment['method']?.toString() ?? 'Payment';
        final paidOn = method.toLowerCase() == 'cash'
            ? _fullDate(payment['paid_at'])
            : _fullDateTime(payment['paid_at']);
        final reference = payment['reference']?.toString().trim();
        return <String>[
          method,
          money(payment['amount']),
          paidOn,
          _fullDateTime(payment['recorded_at']),
          reference?.isNotEmpty == true ? reference! : 'N/A',
        ];
      }).toList();
      pdf.addPage(pw.MultiPage(pageFormat: PdfPageFormat.a4.landscape, build: (_) => [
        pw.Text('StayBuddy - Hostel Rent Payment Receipt', style: pw.TextStyle(fontSize: 22, fontWeight: pw.FontWeight.bold)),
        pw.SizedBox(height: 5),
        pw.Text('${widget.hostelName}  |  Student: ${student?['name'] ?? 'Student'}'),
        pw.SizedBox(height: 14),
        pw.Table.fromTextArray(headers: const ['Rent month', 'Due date', 'Total rent', 'Amount paid', 'Balance', 'Status'], data: [[
          _monthName(invoice['billing_month']) ?? 'Rent invoice',
          _fullDate(invoice['due_date']),
          money(invoice['amount']),
          money(invoice['paid_amount']),
          money(invoice['remaining_amount']),
          _isPaidLate(invoice) ? 'Paid late' : _statusLabel('${invoice['status'] ?? 'pending'}'),
        ]]),
        pw.SizedBox(height: 14),
        pw.Text('Payment details', style: pw.TextStyle(fontSize: 14, fontWeight: pw.FontWeight.bold)),
        pw.SizedBox(height: 6),
        if (rows.isEmpty)
          pw.Text('No payment has been recorded for this rent invoice.')
        else
          pw.Table.fromTextArray(headers: const ['Method', 'Amount', 'Paid on', 'Recorded at', 'Reference'], data: rows),
      ]));
      await Printing.sharePdf(
        bytes: await pdf.save(),
        filename: 'staybuddy-rent-receipt-${_monthName(invoice['billing_month'])?.replaceAll(' ', '-') ?? invoiceId}.pdf',
      );
    } catch (error) {
      if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))));
    } finally {
      if (mounted) setState(() => _receiptExportingId = null);
    }
  }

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
              child: Column(
                children: [
                  _header(),
                  Expanded(
                    child: Center(
                      child: SizedBox(
                        width: ResponsiveShell.isWebPreview(context)
                            ? 900
                            : double.infinity,
                        child: _loading
                            ? const Center(
                                child: CircularProgressIndicator(
                                  color: AppTheme.tealMint,
                                ),
                              )
                            : RefreshIndicator(
                                color: AppTheme.tealMint,
                                backgroundColor: const Color(0xFF064846),
                                onRefresh: _loadMonth,
                                child: _content(),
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

  Widget _header() => Padding(
        padding: const EdgeInsets.fromLTRB(12, 8, 18, 8),
        child: Row(
          children: [
            IconButton(
              tooltip: 'Back',
              onPressed: () => Navigator.maybePop(context),
              icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
              style: IconButton.styleFrom(
                backgroundColor: const Color(0x33000000),
                minimumSize: const Size(44, 44),
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Hostel Rent',
                    style: GoogleFonts.dmSans(
                      color: Colors.white,
                      fontSize: 18,
                      fontWeight: FontWeight.w800,
                    ),
                  ),
                  Text(
                    widget.hostelName,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: GoogleFonts.dmSans(
                      color: const Color(0xFFB7D8D4),
                      fontSize: 11,
                    ),
                  ),
                ],
              ),
            ),
            IconButton(
              tooltip: 'Download full rent history PDF',
              onPressed: _exporting ? null : _downloadHistory,
              icon: _exporting
                  ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2, color: AppTheme.tealMint))
                  : const Icon(Icons.picture_as_pdf_rounded, color: AppTheme.tealMint),
            ),
            IconButton(
              tooltip: 'Refresh rent records',
              onPressed: _loading ? null : _loadMonth,
              icon: const Icon(Icons.refresh_rounded, color: AppTheme.tealMint),
            ),
          ],
        ),
      );

  Widget _content() {
    final invoices = (_statement['invoices'] as List? ?? const [])
        .whereType<Map>()
        .map((item) => Map<String, dynamic>.from(item))
        .toList();
    final totals = Map<String, dynamic>.from(
      _statement['totals'] as Map? ?? const {},
    );
    return ListView(
      physics: const AlwaysScrollableScrollPhysics(),
      padding: const EdgeInsets.fromLTRB(20, 12, 20, 32),
      children: [
        _monthSelector(),
        const SizedBox(height: 15),
        if (_error == null) ..._unpaidSection(),
        if (_error != null)
          _infoCard(_error!, Icons.cloud_off_rounded)
        else if (invoices.isEmpty)
          _infoCard(
            'No rent invoices were issued for ${_monthNames[_month.month - 1]} ${_month.year}.',
            Icons.receipt_long_rounded,
          )
        else ...[
          _totalsCard(totals),
          const SizedBox(height: 18),
          Text(
            'Invoices for ${_monthNames[_month.month - 1]} ${_month.year}',
            style: GoogleFonts.dmSans(
              color: Colors.white,
              fontSize: 18,
              fontWeight: FontWeight.w800,
            ),
          ),
          const SizedBox(height: 10),
          ...invoices.map(_invoiceCard),
        ],
      ],
    );
  }

  /// Unpaid bills from any month, shown at the top of the month view.
  List<Widget> _unpaidSection() {
    final unpaid = (_unpaid['invoices'] as List? ?? const [])
        .whereType<Map>()
        .map((item) => Map<String, dynamic>.from(item))
        .toList();
    if (unpaid.isEmpty) {
      return [
        _infoCard('You have no unpaid rent. All your invoices are paid.', Icons.check_circle_rounded),
        const SizedBox(height: 18),
      ];
    }
    final remaining = (_unpaid['totals'] as Map?)?['remaining'];
    return [
      Container(
        padding: const EdgeInsets.all(16),
        decoration: BoxDecoration(
          color: const Color(0xB0003030),
          borderRadius: BorderRadius.circular(18),
          border: Border.all(color: Colors.orange.shade300.withOpacity(.6)),
        ),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Row(children: [
            Icon(Icons.pending_actions_rounded, color: Colors.orange.shade300),
            const SizedBox(width: 10),
            Expanded(child: Text('Unpaid rent (${unpaid.length} month${unpaid.length == 1 ? '' : 's'})', style: GoogleFonts.dmSans(color: Colors.orange.shade200, fontSize: 17, fontWeight: FontWeight.w800))),
            Text(formatPkr(remaining), style: GoogleFonts.dmSans(color: Colors.white, fontSize: 17, fontWeight: FontWeight.w800)),
          ]),
          const SizedBox(height: 12),
          ...unpaid.map(_invoiceCard),
        ]),
      ),
      const SizedBox(height: 18),
    ];
  }

  Widget _monthSelector() {
    final now = DateTime.now();
    final canGoNext = _month.isBefore(DateTime(now.year, now.month));
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 6),
      decoration: BoxDecoration(
        color: const Color(0xC900292A),
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: AppTheme.tealMint.withOpacity(.25)),
      ),
      child: Row(
        children: [
          IconButton(
            tooltip: 'Previous month',
            onPressed: _loading ? null : () => _moveMonth(-1),
            icon: const Icon(Icons.chevron_left_rounded),
            color: AppTheme.tealMint,
          ),
          Expanded(
            child: TextButton.icon(
              onPressed: _loading ? null : _chooseMonth,
              icon: const Icon(Icons.calendar_month_rounded, size: 18),
              label: Text(
                '${_monthNames[_month.month - 1]} ${_month.year}',
                style: GoogleFonts.dmSans(
                  color: Colors.white,
                  fontWeight: FontWeight.w800,
                  fontSize: 13,
                ),
              ),
              style: TextButton.styleFrom(foregroundColor: AppTheme.tealMint),
            ),
          ),
          IconButton(
            tooltip: 'Next month',
            onPressed: _loading || !canGoNext ? null : () => _moveMonth(1),
            icon: const Icon(Icons.chevron_right_rounded),
            color: AppTheme.tealMint,
          ),
        ],
      ),
    );
  }

  Widget _totalsCard(Map<String, dynamic> totals) => Container(
        padding: const EdgeInsets.all(16),
        decoration: BoxDecoration(
          gradient: const LinearGradient(
            colors: [Color(0xFF075C52), Color(0xFF063B3A)],
          ),
          borderRadius: BorderRadius.circular(20),
          border: Border.all(color: AppTheme.tealMint.withOpacity(.32)),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'Rent summary',
              style: GoogleFonts.dmSans(
                color: Colors.white,
                fontSize: 16,
                fontWeight: FontWeight.w800,
              ),
            ),
            const SizedBox(height: 13),
            _summaryLine('Total billed', totals['total']),
            _summaryLine('Amount paid', totals['paid'], valueColor: AppTheme.tealMint),
            _summaryLine('Balance due', totals['remaining'], valueColor: AppTheme.tealMint),
          ],
        ),
      );

  Widget _summaryLine(String label, dynamic amount, {Color? valueColor}) => Padding(
        padding: const EdgeInsets.symmetric(vertical: 5),
        child: Row(
          children: [
            Expanded(
              child: Text(
                label,
                style: GoogleFonts.dmSans(
                  color: const Color(0xFFB7D8D4),
                  fontSize: 12,
                ),
              ),
            ),
            Text(
              _money(amount),
              style: GoogleFonts.dmSans(
                color: valueColor ?? Colors.white,
                fontSize: 13,
                fontWeight: FontWeight.w800,
              ),
            ),
          ],
        ),
      );

  Widget _invoiceCard(Map<String, dynamic> invoice) {
    final status = '${invoice['status'] ?? 'pending'}'.toLowerCase();
    final paidLate = _isPaidLate(invoice);
    final paymentHistory = (invoice['payment_history'] as List? ?? const [])
        .whereType<Map>()
        .map((item) => Map<String, dynamic>.from(item))
        .toList();
    final balance = _number(invoice['remaining_amount']);
    final hasBalance = balance > 0 && status != 'cancelled';
    final proofStatus = invoice['proof_status']?.toString();
    final badge = paidLate ? 'Paid late' : _statusLabel(status);
    final badgeColor = paidLate
        ? AppTheme.tealMint
        : status == 'paid'
            ? AppTheme.tealMint
            : status == 'overdue'
                ? AppTheme.tealMint
                : Colors.white70;

    return Container(
      margin: const EdgeInsets.only(bottom: 13),
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: const Color(0xC900292A),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: Colors.white.withOpacity(.11)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Expanded(
                child: Text(
                  invoice['title']?.toString() ?? 'Hostel rent',
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 14,
                    fontWeight: FontWeight.w800,
                  ),
                ),
              ),
              const SizedBox(width: 8),
              _statusBadge(badge, badgeColor),
            ],
          ),
          const SizedBox(height: 4),
          Text(
            _monthName(invoice['billing_month']) ??
                '${_monthNames[_month.month - 1]} ${_month.year}',
            style: GoogleFonts.dmSans(
              color: AppTheme.tealMint,
              fontSize: 12,
              fontWeight: FontWeight.w700,
            ),
          ),
          const SizedBox(height: 14),
          _detailLine('Total rent', _money(invoice['amount'])),
          _detailLine('Amount paid', _money(invoice['paid_amount']),
              valueColor: AppTheme.tealMint),
          _detailLine('Balance', _money(invoice['remaining_amount']),
              valueColor: AppTheme.tealMint),
          _detailLine('Due date', _fullDate(invoice['due_date'])),
          if (paymentHistory.isNotEmpty) ...[
            const SizedBox(height: 10),
            ...paymentHistory.map(_paymentEntry),
            const SizedBox(height: 8),
            Align(
              alignment: Alignment.centerRight,
              child: TextButton.icon(
                onPressed: _receiptExportingId != null
                    ? null
                    : () => _downloadInvoiceReceipt(invoice),
                icon: _receiptExportingId == int.tryParse('${invoice['id']}')
                    ? const SizedBox(width: 15, height: 15, child: CircularProgressIndicator(strokeWidth: 2, color: AppTheme.tealMint))
                    : const Icon(Icons.picture_as_pdf_rounded, size: 17),
                label: const Text('Download payment receipt'),
                style: TextButton.styleFrom(foregroundColor: AppTheme.tealMint),
              ),
            ),
          ] else ...[
            const SizedBox(height: 8),
            _detailLine('Payment method', 'No payment recorded'),
          ],
          if (proofStatus == 'submitted')
            _inlineNotice(
              'Payment receipt submitted and awaiting review.',
              Icons.hourglass_top_rounded,
            ),
          if (proofStatus == 'rejected' || proofStatus == 'needs_clarification')
            _inlineNotice(
              'The latest payment receipt needs attention: ${(proofStatus ?? 'unknown').replaceAll('_', ' ')}.',
              Icons.info_outline_rounded,
            ),
          if (hasBalance) ...[
            const SizedBox(height: 12),
            SizedBox(
              width: double.infinity,
              child: FilledButton.icon(
                onPressed: _uploading || invoice['id'] == null
                    ? null
                    : () async {
                        setState(() => _uploading = true);
                        try {
                          await widget.onUploadReceipt(invoice);
                          await _loadMonth();
                        } finally {
                          if (mounted) setState(() => _uploading = false);
                        }
                      },
                icon: _uploading
                    ? const SizedBox(
                        width: 17,
                        height: 17,
                        child: CircularProgressIndicator(
                          strokeWidth: 2,
                          color: Colors.white,
                        ),
                      )
                    : const Icon(Icons.upload_file_rounded),
                label: Text(_uploading ? 'Please wait…' : 'Upload payment receipt'),
                style: FilledButton.styleFrom(
                  backgroundColor: AppTheme.teal,
                  foregroundColor: Colors.white,
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(14),
                  ),
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _paymentEntry(Map<String, dynamic> payment) {
    final method = payment['method']?.toString().trim();
    return Container(
      margin: const EdgeInsets.only(top: 7),
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(.14),
        borderRadius: BorderRadius.circular(14),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          _detailLine('Payment method', method?.isNotEmpty == true ? method! : 'Not recorded'),
          _detailLine('Payment date/time', _fullDateTime(payment['recorded_at'])),
        ],
      ),
    );
  }

  Widget _detailLine(String label, String value, {Color? valueColor}) => Padding(
        padding: const EdgeInsets.symmetric(vertical: 4),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Expanded(
              flex: 4,
              child: Text(
                label,
                style: GoogleFonts.dmSans(
                  color: const Color(0xFF9FC1BE),
                  fontSize: 11,
                ),
              ),
            ),
            const SizedBox(width: 8),
            Expanded(
              flex: 6,
              child: Text(
                value,
                textAlign: TextAlign.end,
                softWrap: true,
                style: GoogleFonts.dmSans(
                  color: valueColor ?? Colors.white,
                  fontSize: 11,
                  fontWeight: FontWeight.w700,
                  height: 1.35,
                ),
              ),
            ),
          ],
        ),
      );

  Widget _statusBadge(String label, Color color) => Container(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
        decoration: BoxDecoration(
          color: color.withOpacity(.12),
          borderRadius: BorderRadius.circular(20),
        ),
        child: Text(
          label,
          style: GoogleFonts.dmSans(
            color: color,
            fontSize: 9,
            fontWeight: FontWeight.w800,
          ),
        ),
      );

  Widget _inlineNotice(String text, IconData icon) => Container(
        margin: const EdgeInsets.only(top: 10),
        padding: const EdgeInsets.all(11),
        decoration: BoxDecoration(
          color: AppTheme.tealMint.withOpacity(.08),
          borderRadius: BorderRadius.circular(13),
          border: Border.all(color: AppTheme.tealMint.withOpacity(.18)),
        ),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Icon(icon, size: 17, color: AppTheme.tealMint),
            const SizedBox(width: 8),
            Expanded(
              child: Text(
                text,
                style: GoogleFonts.dmSans(
                  color: const Color(0xFFB7D8D4),
                  fontSize: 11,
                ),
              ),
            ),
          ],
        ),
      );

  Widget _infoCard(String message, IconData icon) => Container(
        padding: const EdgeInsets.all(17),
        decoration: BoxDecoration(
          color: const Color(0xCC002B2A),
          borderRadius: BorderRadius.circular(18),
          border: Border.all(color: Colors.white.withOpacity(.1)),
        ),
        child: Row(
          children: [
            Icon(icon, color: AppTheme.tealMint),
            const SizedBox(width: 12),
            Expanded(
              child: Text(
                message,
                style: GoogleFonts.dmSans(
                  color: const Color(0xFFB7D8D4),
                  fontSize: 12,
                ),
              ),
            ),
          ],
        ),
      );

  String _statusLabel(String status) {
    switch (status) {
      case 'paid':
        return 'Paid';
      case 'overdue':
        return 'Overdue';
      case 'cancelled':
        return 'Cancelled';
      default:
        return 'Due';
    }
  }

  String _money(dynamic value) {
    return formatPkr(value);
  }

  double _number(dynamic value) =>
      value is num ? value.toDouble() : double.tryParse('$value') ?? 0;

  String? _monthName(dynamic raw) {
    // PostgreSQL DATE values may arrive as midnight UTC. Convert to the
    // device's local date before reading the month, since a DATE serialized
    // at midnight UTC can fall on the previous local calendar day.
    final parsed = DateTime.tryParse(raw?.toString() ?? '')?.toLocal();
    if (parsed == null) return null;
    return '${_monthNames[parsed.month - 1]} ${parsed.year}';
  }

  String _fullDate(dynamic raw) {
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
    return '${weekdays[date.weekday - 1]}, ${date.day} ${_monthNames[date.month - 1]} ${date.year}';
  }

  String _fullDateTime(dynamic raw) {
    final parsed = DateTime.tryParse(raw?.toString() ?? '');
    if (parsed == null) return 'Not recorded';
    final date = parsed.toLocal();
    final hour = date.hour % 12 == 0 ? 12 : date.hour % 12;
    final minute = date.minute.toString().padLeft(2, '0');
    return '${_fullDate(date)} · $hour:$minute ${date.hour < 12 ? 'AM' : 'PM'}';
  }
}
