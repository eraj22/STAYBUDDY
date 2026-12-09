import '../../../utils/save_bytes.dart';
import '../../../utils/validators.dart';

import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../../api.dart';
import '../../../theme.dart';
import '../../../utils/currency.dart';
import '../../../widgets/responsive_shell.dart';
import '../../../widgets/video_background.dart';
import '../../../widgets/web_centered.dart';

class OwnerFeesScreen extends StatefulWidget {
  final String hostelName;
  const OwnerFeesScreen({super.key, required this.hostelName});

  @override
  State<OwnerFeesScreen> createState() => _OwnerFeesScreenState();
}

class _OwnerFeesScreenState extends State<OwnerFeesScreen> {
  DateTime _month = DateTime(DateTime.now().year, DateTime.now().month);
  List<dynamic> _records = const [];
  bool _loading = true;

  String get _monthKey =>
      '${_month.year.toString().padLeft(4, '0')}-${_month.month.toString().padLeft(2, '0')}-01';
  String get _monthLabel =>
      const [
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
      ][_month.month - 1] +
      ' ${_month.year}';

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    setState(() => _loading = true);
    try {
      final records = await Api().getOwnerFeeRecords(_monthKey);
      if (mounted) setState(() => _records = records);
    } catch (error) {
      if (mounted)
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Could not load rent records: $error')),
        );
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  num _number(dynamic value) =>
      value is num ? value : num.tryParse('$value') ?? 0;
  String _money(dynamic value) => formatPkr(value);

  Future<void> _setup(Map<String, dynamic> record) async {
    try {
      await Api().setupOwnerRentRecord(
        bookingId: _number(record['booking_id']).toInt(),
        billingMonth: _monthKey,
      );
      await _load();
    } catch (error) {
      if (mounted)
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('$error')));
    }
  }

  Future<void> _cash(Map<String, dynamic> record) async {
    final amount = TextEditingController(
      text: _number(record['remaining_amount']).toStringAsFixed(0),
    );
    DateTime receivedOn = DateTime.now();
    final save = await showDialog<bool>(
      context: context,
      useRootNavigator: false,
      builder: (dialogContext) => StatefulBuilder(
        builder: (context, setDialogState) => AlertDialog(
          // 10.32: readable on the dark dialog — labels above the boxes,
          // light text, and a wider, clearer layout.
          backgroundColor: const Color(0xFF063B3D),
          titlePadding: const EdgeInsets.fromLTRB(26, 24, 26, 4),
          contentPadding: const EdgeInsets.fromLTRB(26, 12, 26, 6),
          actionsPadding: const EdgeInsets.fromLTRB(26, 8, 26, 22),
          title: Text(
            'Record cash rent payment',
            style: GoogleFonts.dmSans(fontWeight: FontWeight.w800, fontSize: 20, color: Colors.white),
          ),
          content: SizedBox(
            width: 400,
            child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text('${record['student_name'] ?? 'Resident'}', style: GoogleFonts.dmSans(color: const Color(0xFFD7E7E4), fontSize: 14)),
              const SizedBox(height: 16),
              Text('Amount (PKR)', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13.5, fontWeight: FontWeight.w700)),
              const SizedBox(height: 6),
              TextField(
                controller: amount,
                keyboardType: TextInputType.number,
                inputFormatters: Validators.digitsOnly,
                style: GoogleFonts.dmSans(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w700),
                decoration: InputDecoration(
                  filled: true,
                  fillColor: const Color(0xFF0A3C3B),
                  prefixText: 'PKR  ',
                  prefixStyle: GoogleFonts.dmSans(color: const Color(0xFFB4CCC8), fontSize: 15),
                  border: OutlineInputBorder(borderRadius: BorderRadius.circular(12), borderSide: BorderSide.none),
                ),
              ),
              const SizedBox(height: 14),
              Text('Payment method', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13.5, fontWeight: FontWeight.w700)),
              const SizedBox(height: 6),
              Container(
                width: double.infinity,
                padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 14),
                decoration: BoxDecoration(color: const Color(0xFF0A3C3B), borderRadius: BorderRadius.circular(12)),
                child: Row(children: [
                  const Icon(Icons.payments_outlined, color: AppTheme.tealMint, size: 20),
                  const SizedBox(width: 10),
                  Text('Cash', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 15, fontWeight: FontWeight.w600)),
                ]),
              ),
              const SizedBox(height: 14),
              Text('Received on', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13.5, fontWeight: FontWeight.w700)),
              const SizedBox(height: 6),
              OutlinedButton.icon(
                style: OutlinedButton.styleFrom(
                  foregroundColor: Colors.white,
                  side: BorderSide(color: AppTheme.tealMint.withOpacity(.5)),
                  minimumSize: const Size(double.infinity, 48),
                  alignment: Alignment.centerLeft,
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                ),
                onPressed: () async {
                  final picked = await showDatePicker(
                    context: context,
                    useRootNavigator: false,
                    initialDate: receivedOn,
                    firstDate: DateTime(2020),
                    lastDate: DateTime(2100),
                  );
                  if (picked != null) setDialogState(() => receivedOn = picked);
                },
                icon: const Icon(Icons.calendar_today_outlined, color: AppTheme.tealMint, size: 18),
                label: Text(
                  '${receivedOn.day}/${receivedOn.month}/${receivedOn.year}',
                  style: GoogleFonts.dmSans(fontSize: 15),
                ),
              ),
            ],
          ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(dialogContext, false),
              child: Text('Cancel', style: GoogleFonts.dmSans(color: AppTheme.tealMint, fontSize: 15, fontWeight: FontWeight.w700)),
            ),
            FilledButton(
              style: FilledButton.styleFrom(backgroundColor: AppTheme.teal, minimumSize: const Size(140, 46), shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12))),
              onPressed: () => Navigator.pop(dialogContext, true),
              child: Text('Mark paid', style: GoogleFonts.dmSans(fontSize: 15, fontWeight: FontWeight.w700)),
            ),
          ],
        ),
      ),
    );
    if (save != true) return;
    try {
      await Api().recordOwnerCashFeePayment(
        invoiceId: _number(record['invoice_id']).toInt(),
        amount: double.parse(amount.text),
        receivedOn:
            '${receivedOn.year.toString().padLeft(4, '0')}-${receivedOn.month.toString().padLeft(2, '0')}-${receivedOn.day.toString().padLeft(2, '0')}',
        paymentMethod: 'Cash',
      );
      await _load();
    } catch (error) {
      if (mounted)
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Could not record payment: $error')),
        );
    }
  }

  Future<void> _reviewOnlineReceipt(Map<String, dynamic> record) async {
    final receiptId = _number(record['receipt_id']).toInt();
    if (receiptId <= 0) return;
    try {
      final response = await Api().downloadFeeReceipt(receiptId);
      if (!mounted) return;
      final contentType = response.headers['content-type'] ?? record['receipt_content_type']?.toString() ?? '';
      final isImage = contentType.startsWith('image/');
      if (!isImage) {
        await saveBytes(response.bodyBytes, record['receipt_filename']?.toString() ?? 'payment-receipt.pdf', contentType);
      }
      var paymentMethod = 'Online';
      var paymentDate = DateTime.now();
      final approval = await showDialog<(String, DateTime)?>(
        context: context,
        builder: (dialogContext) => StatefulBuilder(builder: (context, setLocal) => AlertDialog(
          title: Text('Online payment receipt', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800)),
          content: SingleChildScrollView(
            child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text(record['receipt_filename']?.toString() ?? 'Payment receipt', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700)),
              const SizedBox(height: 4),
              Text('Amount: ${_money(record['receipt_amount'])}', style: GoogleFonts.dmSans(color: AppTheme.textMuted)),
              const SizedBox(height: 10),
              DropdownButtonFormField<String>(value: paymentMethod, decoration: const InputDecoration(labelText: 'Verified payment method'), items: const [DropdownMenuItem(value: 'Online', child: Text('Online transfer')), DropdownMenuItem(value: 'Cash', child: Text('Cash'))], onChanged: (value) { if (value != null) setLocal(() => paymentMethod = value); }),
              OutlinedButton.icon(onPressed: () async { final picked = await showDatePicker(context: context, initialDate: paymentDate, firstDate: DateTime(2000), lastDate: DateTime.now()); if (picked != null) setLocal(() => paymentDate = DateTime(picked.year, picked.month, picked.day)); }, icon: const Icon(Icons.calendar_month_rounded), label: Text('Actual payment date · ${paymentDate.day}/${paymentDate.month}/${paymentDate.year}')),
              const SizedBox(height: 14),
              if (isImage) ClipRRect(borderRadius: BorderRadius.circular(12), child: Image.memory(response.bodyBytes, fit: BoxFit.contain))
              else Text('This PDF receipt has opened as a download. Review it, then approve only if the payment is correct.', style: GoogleFonts.dmSans(height: 1.4)),
            ]),
          ),
          actions: [
            TextButton(onPressed: () => Navigator.pop(dialogContext), child: const Text('Close')),
            FilledButton.icon(onPressed: () => Navigator.pop(dialogContext, (paymentMethod, paymentDate)), icon: const Icon(Icons.verified_rounded), label: const Text('Confirm payment')),
          ],
        )),
      );
      if (approval == null) return;
      await Api().reviewOwnerFeeReceipt(receiptId: receiptId, status: 'verified', paymentMethod: approval.$1, paidAt: approval.$2);
      await _load();
    } catch (error) {
      if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Could not open or approve receipt: $error')));
    }
  }

  @override
  Widget build(BuildContext context) => ResponsiveShell(
    child: Scaffold(
      backgroundColor: Colors.transparent,
      body: VideoBackground(
          webMaxWidth: WebCentered.page,
        assetPath: 'assets/images/background.mp4',
        overlayOpacity: .52,
        cardMargin: const EdgeInsets.all(14),
        cardRadius: 32,
        child: SafeArea(
          child: RefreshIndicator(
            onRefresh: _load,
            child: ListView(
              padding: const EdgeInsets.all(20),
              children: [
                Row(
                  children: [
                    IconButton(
                      onPressed: () => Navigator.pop(context),
                      icon: const Icon(
                        Icons.arrow_back_rounded,
                        color: Colors.white,
                      ),
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        'Hostel Rent',
                        style: GoogleFonts.dmSans(
                          color: Colors.white,
                          fontWeight: FontWeight.w700,
                          fontSize: 28,
                        ),
                      ),
                    ),
                    IconButton(
                      onPressed: _load,
                      icon: const Icon(
                        Icons.refresh_rounded,
                        color: AppTheme.tealMint,
                      ),
                    ),
                  ],
                ),
                Text(
                  widget.hostelName,
                  style: GoogleFonts.dmSans(
                    color: Colors.white70,
                    fontSize: 11,
                  ),
                ),
                const SizedBox(height: 22),
                Container(
                  padding: const EdgeInsets.all(16),
                  decoration: BoxDecoration(
                    color: const Color(0xE609292B),
                    borderRadius: BorderRadius.circular(20),
                    border: Border.all(color: Colors.white12),
                  ),
                  child: Row(
                    children: [
                      IconButton(
                        onPressed: () {
                          setState(
                            () => _month = DateTime(
                              _month.year,
                              _month.month - 1,
                            ),
                          );
                          _load();
                        },
                        icon: const Icon(
                          Icons.chevron_left_rounded,
                          color: Colors.white,
                        ),
                      ),
                      Expanded(
                        child: Column(
                          children: [
                            Text(
                              _monthLabel,
                              style: GoogleFonts.dmSans(
                                color: Colors.white,
                                fontWeight: FontWeight.w800,
                              ),
                            ),
                            Text(
                              'Monthly resident rent register',
                              style: GoogleFonts.dmSans(
                                color: Colors.white54,
                                fontSize: 9,
                              ),
                            ),
                          ],
                        ),
                      ),
                      IconButton(
                        onPressed: () {
                          setState(
                            () => _month = DateTime(
                              _month.year,
                              _month.month + 1,
                            ),
                          );
                          _load();
                        },
                        icon: const Icon(
                          Icons.chevron_right_rounded,
                          color: Colors.white,
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(height: 18),
                if (_loading)
                  const Center(
                    child: Padding(
                      padding: EdgeInsets.all(40),
                      child: CircularProgressIndicator(
                        color: AppTheme.tealMint,
                      ),
                    ),
                  )
                else if (_records.isEmpty)
                  Padding(
                    padding: const EdgeInsets.all(30),
                    child: Text(
                      'No registered residents found for this hostel.',
                      textAlign: TextAlign.center,
                      style: GoogleFonts.dmSans(color: Colors.white70),
                    ),
                  )
                else
                  ..._records.map(
                    (raw) => _recordCard(Map<String, dynamic>.from(raw as Map)),
                  ),
              ],
            ),
          ),
        ),
      ),
    ),
  );

  Widget _recordCard(Map<String, dynamic> record) {
    final invoice = record['invoice_id'] != null;
    final remaining = _number(record['remaining_amount']);
    final fullyPaid = invoice && remaining <= 0;
    final receiptSubmitted = record['receipt_status']?.toString() == 'submitted';
    final color = fullyPaid ? AppTheme.tealMint : const Color(0xFFFFC978);
    return Container(
      margin: const EdgeInsets.only(bottom: 12),
      padding: const EdgeInsets.all(15),
      decoration: BoxDecoration(
        color: const Color(0xE609292B),
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: Colors.white12),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              CircleAvatar(
                backgroundColor: AppTheme.teal.withOpacity(.25),
                child: Text(
                  (record['student_name']?.toString().isNotEmpty ?? false)
                      ? record['student_name'].toString()[0].toUpperCase()
                      : '?',
                  style: const TextStyle(color: AppTheme.tealMint),
                ),
              ),
              const SizedBox(width: 10),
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
                    Text(
                      '${record['floor_label'] ?? '-'} · Room ${record['room_number'] ?? '-'} · Bed ${record['bed_number'] ?? '-'}',
                      style: GoogleFonts.dmSans(
                        color: Colors.white60,
                        fontSize: 9,
                      ),
                    ),
                  ],
                ),
              ),
              Chip(
                label: Text(
                  fullyPaid
                      ? 'Paid'
                      : invoice
                      ? 'Due'
                      : 'Not set up',
                ),
                backgroundColor: color.withOpacity(.16),
                labelStyle: GoogleFonts.dmSans(
                  color: color,
                  fontSize: 9,
                  fontWeight: FontWeight.w800,
                ),
              ),
            ],
          ),
          const SizedBox(height: 12),
          Divider(color: Colors.white.withOpacity(.08)),
          Text(
            'Rent: ${_money(invoice ? record['invoice_amount'] : record['room_monthly_rent'])}',
            style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 10),
          ),
          const SizedBox(height: 12),
          SizedBox(
            width: double.infinity,
            child: ElevatedButton.icon(
              onPressed: !invoice
                  ? () => _setup(record)
                  : fullyPaid
                  ? null
                  : receiptSubmitted
                  ? () => _reviewOnlineReceipt(record)
                  : () => _cash(record),
              icon: Icon(
                !invoice
                    ? Icons.receipt_long_outlined
                    : Icons.payments_outlined,
                size: 16,
              ),
              label: Text(
                !invoice
                    ? 'Create rent record'
                    : fullyPaid
                    ? 'Rent paid'
                    : receiptSubmitted
                    ? 'View receipt & mark paid'
                    : 'Record payment',
              ),
              style: ElevatedButton.styleFrom(
                backgroundColor: AppTheme.teal,
                foregroundColor: Colors.white,
                disabledBackgroundColor: Colors.white12,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
