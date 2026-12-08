import 'package:flutter/material.dart';
import '../widgets/hostel_details_sheet.dart';
import 'package:google_fonts/google_fonts.dart';

import '../api.dart';
import '../theme.dart';
import '../widgets/responsive_shell.dart';
import 'student_hostel_access_screen.dart';
import '../widgets/web_centered.dart';
import '../widgets/video_background.dart';
import '../widgets/web_ink.dart';

class MyBookingsScreen extends StatefulWidget {
  const MyBookingsScreen({super.key});

  @override
  State<MyBookingsScreen> createState() => _MyBookingsScreenState();
}

class _MyBookingsScreenState extends State<MyBookingsScreen>
    with SingleTickerProviderStateMixin {
  late final TabController _tabs;

  final List<Map<String, dynamic>> _bookings = [];

  bool _loading = true;
  String? _error;

  @override
  void initState() {
    super.initState();
    _tabs = TabController(length: 3, vsync: this);
    _loadBookings();
  }

  @override
  void dispose() {
    _tabs.dispose();
    super.dispose();
  }

  Future<void> _loadBookings() async {
    if (mounted) {
      setState(() {
        _loading = true;
        _error = null;
      });
    }

    try {
      final rows = await Api().getBookings();

      final mapped = rows
          .whereType<Map>()
          .map((row) => _mapBooking(Map<String, dynamic>.from(row)))
          .toList();

      if (!mounted) return;

      setState(() {
        _bookings
          ..clear()
          ..addAll(mapped);
        _loading = false;
      });
    } catch (e) {
      if (!mounted) return;

      setState(() {
        _loading = false;
        _error = e.toString();
      });
    }
  }

  Map<String, dynamic> _mapBooking(Map<String, dynamic> raw) {
    final statusRaw =
        (raw['status'] ?? 'pending').toString().trim().toLowerCase();

    final locationParts = <String>[
      if ((raw['hostel_area'] ?? '').toString().trim().isNotEmpty)
        raw['hostel_area'].toString().trim(),
      if ((raw['hostel_city'] ?? '').toString().trim().isNotEmpty)
        raw['hostel_city'].toString().trim(),
    ];

    final roomId = raw['room_id'];
    final price = _toInt(raw['single_room_price']);

    return {
      'id': _toInt(raw['id']),
      'hostelId': _toInt(raw['hostel_id']),
      'hostel': (raw['hostel_name'] ?? 'Hostel').toString(),
      'city': locationParts.isEmpty ? 'Location not available' : locationParts.join(' · '),
      'room': roomId == null ? 'Not assigned' : 'Room #$roomId',
      'checkIn': _formatDate(raw['check_in']),
      'checkOut': _formatDate(raw['check_out']),
      'duration': _durationText(raw['check_in'], raw['check_out']),
      'total': price,
      'statusRaw': statusRaw,
      'status': _displayStatus(statusRaw),
      'createdAt': raw['created_at'],
    };
  }

  int _toInt(dynamic value) {
    if (value is int) return value;
    if (value is num) return value.toInt();
    return int.tryParse(value?.toString() ?? '') ?? 0;
  }

  String _displayStatus(String status) {
    switch (status) {
      case 'confirmed':
        return 'Confirmed';
      case 'completed':
        return 'Completed';
      case 'cancelled':
        return 'Cancelled';
      case 'pending':
      default:
        return 'Pending';
    }
  }

  String _formatDate(dynamic value) {
    if (value == null) return '-';

    final parsed = DateTime.tryParse(value.toString());
    if (parsed == null) return value.toString();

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

    return '${parsed.day.toString().padLeft(2, '0')} ${months[parsed.month - 1]} ${parsed.year}';
  }

  String _durationText(dynamic checkIn, dynamic checkOut) {
    final start = DateTime.tryParse(checkIn?.toString() ?? '');
    final end = DateTime.tryParse(checkOut?.toString() ?? '');

    if (start == null || end == null) return '-';

    final days = end.difference(start).inDays;

    if (days <= 0) return '-';
    if (days % 30 == 0) {
      final months = days ~/ 30;
      return '$months ${months == 1 ? 'month' : 'months'}';
    }

    return '$days days';
  }

  List<Map<String, dynamic>> _filtered(String status) {
    if (status == 'All') return _bookings;

    if (status == 'Past') {
      return _bookings
          .where((b) =>
              b['statusRaw'] == 'completed' || b['statusRaw'] == 'cancelled')
          .toList();
    }

    final wanted = status.toLowerCase();
    return _bookings.where((b) => b['statusRaw'] == wanted).toList();
  }

  Color _statusColor(String status) {
    switch (status) {
      case 'Confirmed':
        return AppTheme.green;
      case 'Completed':
        return const Color(0xFF185FA5);
      case 'Cancelled':
        return Colors.red.shade600;
      case 'Pending':
      default:
        return Colors.orange.shade700;
    }
  }

  Color _statusBgColor(String status) {
    switch (status) {
      case 'Confirmed':
        return AppTheme.greenLight;
      case 'Completed':
        return const Color(0xFFE3EEF9);
      case 'Cancelled':
        return Colors.red.shade50;
      case 'Pending':
      default:
        return Colors.orange.shade50;
    }
  }

  Future<void> _showComplaintDialog(Map<String, dynamic> booking) async {
    final descriptionCtrl = TextEditingController();

    String category = 'Maintenance';
    String severity = 'medium';
    bool isAnonymous = false;
    bool submitting = false;

    await showDialog<void>(
      context: context,
      barrierDismissible: !submitting,
      builder: (dialogContext) {
        return StatefulBuilder(
          builder: (context, setDialogState) {
            Future<void> submitComplaint() async {
              final description = descriptionCtrl.text.trim();

              if (description.isEmpty) {
                ScaffoldMessenger.of(this.context).showSnackBar(
                  const SnackBar(
                    content: Text('Please describe your complaint first.'),
                    behavior: SnackBarBehavior.floating,
                  ),
                );
                return;
              }

              final hostelId = booking['hostelId'] as int;
              if (hostelId <= 0) {
                ScaffoldMessenger.of(this.context).showSnackBar(
                  const SnackBar(
                    content: Text('Could not determine hostel for this booking.'),
                    behavior: SnackBarBehavior.floating,
                  ),
                );
                return;
              }

              setDialogState(() => submitting = true);

              try {
                await Api().fileComplaint(
                  hostelId: hostelId,
                  category: category,
                  severity: severity,
                  description: description,
                  isAnonymous: isAnonymous,
                );

                if (!mounted) return;

                Navigator.of(dialogContext).pop();

                ScaffoldMessenger.of(this.context).showSnackBar(
                  SnackBar(
                    content: Text(
                      'Complaint submitted successfully.',
                      style: GoogleFonts.dmSans(),
                    ),
                    backgroundColor: AppTheme.tealDeep,
                    behavior: SnackBarBehavior.floating,
                    margin: const EdgeInsets.all(16),
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(12),
                    ),
                  ),
                );
              } catch (e) {
                if (!mounted) return;

                setDialogState(() => submitting = false);

                ScaffoldMessenger.of(this.context).showSnackBar(
                  SnackBar(
                    content: Text(
                      'Complaint could not be submitted: $e',
                      style: GoogleFonts.dmSans(),
                    ),
                    backgroundColor: Colors.red.shade600,
                    behavior: SnackBarBehavior.floating,
                    margin: const EdgeInsets.all(16),
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(12),
                    ),
                  ),
                );
              }
            }

            return AlertDialog(
              backgroundColor: AppTheme.card,
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(22),
              ),
              titlePadding: const EdgeInsets.fromLTRB(20, 20, 20, 8),
              contentPadding: const EdgeInsets.fromLTRB(20, 8, 20, 12),
              actionsPadding: const EdgeInsets.fromLTRB(12, 0, 12, 12),
              title: Row(
                children: [
                  Container(
                    width: 40,
                    height: 40,
                    decoration: BoxDecoration(
                      color: AppTheme.teal.withOpacity(0.10),
                      shape: BoxShape.circle,
                    ),
                    child: const Icon(
                      Icons.report_problem_outlined,
                      color: AppTheme.teal,
                      size: 20,
                    ),
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      'Submit Complaint',
                      style: GoogleFonts.dmSans(
                        fontSize: 18,
                        fontWeight: FontWeight.w700,
                        color: AppTheme.textPrimary,
                      ),
                    ),
                  ),
                ],
              ),
              content: SingleChildScrollView(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      booking['hostel'] as String,
                      style: GoogleFonts.dmSans(
                        fontSize: 12,
                        fontWeight: FontWeight.w700,
                        color: AppTheme.teal,
                      ),
                    ),
                    const SizedBox(height: 14),
                    SwitchListTile.adaptive(
                      value: isAnonymous,
                      contentPadding: EdgeInsets.zero,
                      activeColor: AppTheme.teal,
                      title: Text('Submit anonymously', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700, color: AppTheme.textPrimary)),
                      subtitle: Text('Your identity is hidden from wardens and the owner.', style: GoogleFonts.dmSans(fontSize: 11, color: AppTheme.textMuted)),
                      onChanged: submitting ? null : (value) => setDialogState(() => isAnonymous = value),
                    ),
                    const SizedBox(height: 6),
                    Text(
                      'Category',
                      style: GoogleFonts.dmSans(
                        fontSize: 12,
                        fontWeight: FontWeight.w700,
                        color: AppTheme.textPrimary,
                      ),
                    ),
                    const SizedBox(height: 6),
                    DropdownButtonFormField<String>(
                      value: category,
                      decoration: InputDecoration(
                        filled: true,
                        fillColor: AppTheme.bg,
                        border: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(12),
                          borderSide: BorderSide(color: AppTheme.border),
                        ),
                        enabledBorder: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(12),
                          borderSide: BorderSide(color: AppTheme.border),
                        ),
                      ),
                      items: const [
                        DropdownMenuItem(
                          value: 'Maintenance',
                          child: Text('Maintenance'),
                        ),
                        DropdownMenuItem(
                          value: 'Internet',
                          child: Text('Internet / WiFi'),
                        ),
                        DropdownMenuItem(
                          value: 'Cleanliness',
                          child: Text('Cleanliness'),
                        ),
                        DropdownMenuItem(
                          value: 'Security',
                          child: Text('Security'),
                        ),
                        DropdownMenuItem(
                          value: 'Food',
                          child: Text('Food / Mess'),
                        ),
                        DropdownMenuItem(
                          value: 'Other',
                          child: Text('Other'),
                        ),
                      ],
                      onChanged: submitting
                          ? null
                          : (value) {
                              if (value != null) {
                                setDialogState(() => category = value);
                              }
                            },
                    ),
                    const SizedBox(height: 14),
                    Text(
                      'Severity',
                      style: GoogleFonts.dmSans(
                        fontSize: 12,
                        fontWeight: FontWeight.w700,
                        color: AppTheme.textPrimary,
                      ),
                    ),
                    const SizedBox(height: 6),
                    DropdownButtonFormField<String>(
                      value: severity,
                      decoration: InputDecoration(
                        filled: true,
                        fillColor: AppTheme.bg,
                        border: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(12),
                          borderSide: BorderSide(color: AppTheme.border),
                        ),
                        enabledBorder: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(12),
                          borderSide: BorderSide(color: AppTheme.border),
                        ),
                      ),
                      items: const [
                        DropdownMenuItem(value: 'low', child: Text('Low')),
                        DropdownMenuItem(value: 'medium', child: Text('Medium')),
                        DropdownMenuItem(value: 'high', child: Text('High')),
                        DropdownMenuItem(value: 'urgent', child: Text('Urgent')),
                      ],
                      onChanged: submitting
                          ? null
                          : (value) {
                              if (value != null) {
                                setDialogState(() => severity = value);
                              }
                            },
                    ),
                    const SizedBox(height: 14),
                    Text(
                      'Description',
                      style: GoogleFonts.dmSans(
                        fontSize: 12,
                        fontWeight: FontWeight.w700,
                        color: AppTheme.textPrimary,
                      ),
                    ),
                    const SizedBox(height: 6),
                    TextField(
                      controller: descriptionCtrl,
                      enabled: !submitting,
                      maxLines: 4,
                      maxLength: 1000,
                      decoration: InputDecoration(
                        hintText: 'Describe the issue clearly...',
                        hintStyle: GoogleFonts.dmSans(
                          color: AppTheme.textMuted,
                          fontSize: 12,
                        ),
                        filled: true,
                        fillColor: AppTheme.bg,
                        border: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(12),
                          borderSide: BorderSide(color: AppTheme.border),
                        ),
                        enabledBorder: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(12),
                          borderSide: BorderSide(color: AppTheme.border),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              actions: [
                TextButton(
                  onPressed:
                      submitting ? null : () => Navigator.of(dialogContext).pop(),
                  child: Text(
                    'Cancel',
                    style: GoogleFonts.dmSans(
                      color: AppTheme.textMuted,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
                ElevatedButton.icon(
                  onPressed: submitting ? null : submitComplaint,
                  icon: submitting
                      ? const SizedBox(
                          width: 15,
                          height: 15,
                          child: CircularProgressIndicator(
                            strokeWidth: 2,
                            color: Colors.white,
                          ),
                        )
                      : const Icon(Icons.send_rounded, size: 16),
                  label: Text(
                    submitting ? 'Submitting...' : 'Submit',
                    style: GoogleFonts.dmSans(fontWeight: FontWeight.w700),
                  ),
                  style: ElevatedButton.styleFrom(
                    backgroundColor: AppTheme.teal,
                    foregroundColor: Colors.white,
                    elevation: 0,
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(11),
                    ),
                  ),
                ),
              ],
            );
          },
        );
      },
    );

    descriptionCtrl.dispose();
  }

  void _showBookingDetails(Map<String, dynamic> booking) {
    showHostelDetailsSheet(context, hostelId: booking['hostelId'] as int, bookingId: booking['id'] as int, status: booking['status'] as String);
  }

  Future<void> _deleteBooking(Map<String, dynamic> booking) async {
    final open = booking['statusRaw'] == 'pending' || booking['statusRaw'] == 'confirmed';
    final ok = await showDialog<bool>(
      context: context,
      builder: (d) => AlertDialog(
        title: const Text('Delete this booking?'),
        content: Text(open
            ? 'Your request to ${booking['hostel']} will be cancelled and removed from My Bookings. The hostel will be told that you cancelled.'
            : 'This booking will be removed from My Bookings.'),
        actions: [
          TextButton(onPressed: () => Navigator.pop(d, false), child: const Text('Keep')),
          ElevatedButton(
            onPressed: () => Navigator.pop(d, true),
            style: ElevatedButton.styleFrom(backgroundColor: Colors.red.shade700, foregroundColor: Colors.white),
            child: const Text('Delete'),
          ),
        ],
      ),
    );
    if (ok != true || !mounted) return;
    try {
      await Api().deleteJson('/api/student/bookings/${booking['id']}');
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Booking deleted.')));
      await _loadBookings();
    } catch (e) {
      if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(e.toString().replaceFirst('Exception: ', ''))));
    }
  }

  Future<void> _activateHostelAccess(Map<String, dynamic> booking) async {
    final passwordCtrl = TextEditingController();
    var submitting = false;
    await showDialog<void>(
      context: context,
      builder: (dialogContext) => StatefulBuilder(
        builder: (context, setDialogState) => AlertDialog(
          // 10.27: bigger pop-up with well-sized buttons.
          titlePadding: const EdgeInsets.fromLTRB(28, 26, 28, 6),
          contentPadding: const EdgeInsets.fromLTRB(28, 10, 28, 8),
          actionsPadding: const EdgeInsets.fromLTRB(28, 10, 28, 24),
          title: Text('Hostel password', style: GoogleFonts.dmSans(fontSize: 21, fontWeight: FontWeight.w800)),
          content: SizedBox(
            width: 440,
            child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text('Enter the hostel password from the email the owner sent you.', style: GoogleFonts.dmSans(fontSize: 14, height: 1.4)),
              const SizedBox(height: 16),
              TextField(
                controller: passwordCtrl,
                obscureText: true,
                autofocus: true,
                style: GoogleFonts.dmSans(fontSize: 15),
                decoration: const InputDecoration(
                  labelText: 'Hostel password',
                  prefixIcon: Icon(Icons.key_rounded),
                ),
              ),
            ]),
          ),
          // Cancel at the bottom-left, Continue at the bottom-right.
          actionsAlignment: MainAxisAlignment.spaceBetween,
          actions: [
            SizedBox(
              height: 46,
              child: OutlinedButton(
                style: OutlinedButton.styleFrom(minimumSize: const Size(110, 46), padding: const EdgeInsets.symmetric(horizontal: 18), shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12))),
                onPressed: submitting ? null : () => Navigator.pop(dialogContext),
                child: Text('Cancel', style: GoogleFonts.dmSans(fontSize: 15, fontWeight: FontWeight.w700)),
              ),
            ),
            ElevatedButton(
              style: ElevatedButton.styleFrom(minimumSize: const Size(130, 46), padding: const EdgeInsets.symmetric(horizontal: 18), shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12))),
              onPressed: submitting
                  ? null
                  : () async {
                      if (passwordCtrl.text.trim().isEmpty) return;
                      setDialogState(() => submitting = true);
                      try {
                        await Api().activateHostelAccess(
                          bookingId: booking['id'] as int,
                          password: passwordCtrl.text.trim(),
                        );
                        if (!mounted) return;
                        Navigator.pop(dialogContext);
                        Navigator.of(this.context).pushAndRemoveUntil(
                          MaterialPageRoute(builder: (_) => const StudentHostelAccessScreen(openHubImmediately: true)),
                          (_) => false,
                        );
                      } catch (error) {
                        if (mounted) {
                          ScaffoldMessenger.of(this.context).showSnackBar(
                            SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))),
                          );
                        }
                      } finally {
                        if (context.mounted) setDialogState(() => submitting = false);
                      }
                    },
              child: Text(submitting ? 'Checking...' : 'Continue', style: GoogleFonts.dmSans(fontSize: 15, fontWeight: FontWeight.w700)),
            ),
          ],
        ),
      ),
    );
    passwordCtrl.dispose();
  }

  Widget _detailRow(String label, String value) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 7),
      child: Row(
        children: [
          Expanded(
            child: Text(
              label,
              style: GoogleFonts.dmSans(
                fontSize: 12,
                color: WebInk.muted(context),
              ),
            ),
          ),
          Flexible(
            child: Text(
              value,
              style: GoogleFonts.dmSans(
                fontSize: 12,
                fontWeight: FontWeight.w700,
                color: WebInk.primary(context),
              ),
              textAlign: TextAlign.right,
            ),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final web = ResponsiveShell.isWebPreview(context);
    return ResponsiveShell(
      child: Scaffold(
        backgroundColor: web ? AppTheme.tealDeep : WebInk.surface(context),
        extendBodyBehindAppBar: false,
        appBar: AppBar(
          backgroundColor: web ? const Color(0xFF063B3D) : null,
          title: const Text('My Bookings'),
          leading: IconButton(
            icon: const Icon(Icons.arrow_back_rounded),
            onPressed: () => Navigator.pop(context),
          ),
          bottom: TabBar(
            controller: _tabs,
            // 10.27: on web the tabs sit together in the centred column.
            padding: web ? EdgeInsets.symmetric(horizontal: ((MediaQuery.of(context).size.width - WebCentered.page) / 2).clamp(0, 2000).toDouble()) : null,
            labelStyle: GoogleFonts.dmSans(fontSize: web ? 15 : 13, fontWeight: FontWeight.w700),
            labelColor: Colors.white,
            unselectedLabelColor: Colors.white60,
            indicatorColor: AppTheme.tealMint,
            tabs: const [
              Tab(text: 'All'),
              Tab(text: 'Pending'),
              Tab(text: 'Confirmed'),
            ],
          ),
        ),
        body: web
            ? VideoBackground(
                assetPath: 'assets/images/background.mp4',
                overlayOpacity: .48,
                tintColor: AppTheme.tealDeep,
                tintOpacity: .28,
                webMaxWidth: WebCentered.page,
                child: _buildBody(),
              )
            : WebCentered(maxWidth: WebCentered.page, child: _buildBody()),
      ),
    );
  }

  Widget _buildBody() {
    if (_loading) {
      return const Center(
        child: CircularProgressIndicator(color: AppTheme.teal),
      );
    }

    if (_error != null) {
      return RefreshIndicator(
        onRefresh: _loadBookings,
        child: ListView(
          physics: const AlwaysScrollableScrollPhysics(),
          padding: const EdgeInsets.all(24),
          children: [
            const SizedBox(height: 100),
            Icon(
              Icons.cloud_off_rounded,
              size: 58,
              color: Colors.red.shade300,
            ),
            const SizedBox(height: 14),
            Text(
              'Could not load bookings',
              textAlign: TextAlign.center,
              style: GoogleFonts.dmSans(
                fontSize: 16,
                fontWeight: FontWeight.w700,
                color: WebInk.primary(context),
              ),
            ),
            const SizedBox(height: 8),
            Text(
              _error!,
              textAlign: TextAlign.center,
              style: GoogleFonts.dmSans(
                fontSize: 11,
                color: WebInk.muted(context),
                height: 1.5,
              ),
            ),
            const SizedBox(height: 18),
            Center(
              child: ElevatedButton.icon(
                onPressed: _loadBookings,
                icon: const Icon(Icons.refresh_rounded),
                label: const Text('Try Again'),
              ),
            ),
          ],
        ),
      );
    }

    return TabBarView(
      controller: _tabs,
      children: [
        _buildList(_filtered('All')),
        _buildList(_filtered('Pending')),
        _buildList(_filtered('Confirmed')),
      ],
    );
  }

  Widget _buildList(List<Map<String, dynamic>> items) {
    if (items.isEmpty) {
      return RefreshIndicator(
        onRefresh: _loadBookings,
        child: ListView(
          physics: const AlwaysScrollableScrollPhysics(),
          children: [
            const SizedBox(height: 130),
            Icon(
              Icons.hotel_outlined,
              size: 60,
              color: WebInk.muted(context).withOpacity(0.3),
            ),
            const SizedBox(height: 14),
            Text(
              'No bookings here',
              textAlign: TextAlign.center,
              style: GoogleFonts.dmSans(
                color: WebInk.muted(context),
                fontSize: 16,
              ),
            ),
            const SizedBox(height: 6),
            Text(
              'Your database bookings will appear here',
              textAlign: TextAlign.center,
              style: GoogleFonts.dmSans(
                color: WebInk.muted(context),
                fontSize: 12,
              ),
            ),
          ],
        ),
      );
    }

    return RefreshIndicator(
      onRefresh: _loadBookings,
      child: ListView.builder(
        physics: const AlwaysScrollableScrollPhysics(),
        padding: const EdgeInsets.fromLTRB(16, 16, 16, 24),
        itemCount: items.length,
        itemBuilder: (_, i) => _bookingCard(items[i]),
      ),
    );
  }

  Widget _bookingCard(Map<String, dynamic> b) {
    final status = b['status'] as String;
    final color = _statusColor(status);
    final bgColor = _statusBgColor(status);
    final isConfirmed = b['statusRaw'] == 'confirmed';

    return Container(
      margin: const EdgeInsets.only(bottom: 14),
      decoration: BoxDecoration(
        color: WebInk.card(context),
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: WebInk.border(context), width: 0.5),
        boxShadow: [
          BoxShadow(
            color: Colors.black.withOpacity(0.04),
            blurRadius: 8,
            offset: const Offset(0, 2),
          ),
        ],
      ),
      child: Column(
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 14, 16, 12),
            child: Row(
              children: [
                Container(
                  width: 46,
                  height: 46,
                  decoration: BoxDecoration(
                    gradient: const LinearGradient(
                      colors: [AppTheme.tealDeep, AppTheme.teal],
                      begin: Alignment.topLeft,
                      end: Alignment.bottomRight,
                    ),
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: const Icon(
                    Icons.apartment_rounded,
                    color: Colors.white,
                    size: 22,
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        b['hostel'] as String,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: GoogleFonts.dmSans(
                          fontSize: 16,
                          fontWeight: FontWeight.w700,
                          color: WebInk.primary(context),
                        ),
                      ),
                      const SizedBox(height: 3),
                      Row(
                        children: [
                          Icon(
                            Icons.location_on_rounded,
                            size: 12,
                            color: WebInk.muted(context),
                          ),
                          const SizedBox(width: 3),
                          Expanded(
                            child: Text(
                              b['city'] as String,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: GoogleFonts.dmSans(
                                fontSize: 11,
                                color: WebInk.muted(context),
                              ),
                            ),
                          ),
                        ],
                      ),
                    ],
                  ),
                ),
                const SizedBox(width: 8),
                Container(
                  padding:
                      const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                  decoration: BoxDecoration(
                    color: bgColor,
                    borderRadius: BorderRadius.circular(8),
                  ),
                  child: Text(
                    status,
                    style: GoogleFonts.dmSans(
                      fontSize: 11,
                      fontWeight: FontWeight.w700,
                      color: color,
                    ),
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 4),
          Container(
            margin: const EdgeInsets.fromLTRB(12, 0, 12, 12),
            padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
            decoration: BoxDecoration(
              color: WebInk.surface(context),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: WebInk.border(context), width: 0.5),
            ),
            child: Row(
              children: [
                Icon(
                  Icons.receipt_long_rounded,
                  size: 14,
                  color: WebInk.muted(context),
                ),
                const SizedBox(width: 6),
                Text(
                  'Booking #${b['id']}',
                  style: GoogleFonts.dmSans(
                    fontSize: 12,
                    color: WebInk.muted(context),
                    fontWeight: FontWeight.w600,
                  ),
                ),
                const Spacer(),

              ],
            ),
          ),
          Padding(
            padding: const EdgeInsets.fromLTRB(12, 0, 12, 12),
            child: Row(
              children: [
                Expanded(
                  child: OutlinedButton.icon(
                    onPressed: () => _showBookingDetails(b),
                    icon: const Icon(Icons.info_outline_rounded, size: 15),
                    label: Text(
                      'Details',
                      style: GoogleFonts.dmSans(
                        fontSize: 13,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    style: OutlinedButton.styleFrom(
                      foregroundColor: WebInk.accent(context),
                      side: BorderSide(
                        color: WebInk.accent(context),
                        width: 0.5,
                      ),
                      padding: const EdgeInsets.symmetric(vertical: 10),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                  ),
                ),
                if (b['statusRaw'] == 'pending' && b['id'] != null) ...[
                  const SizedBox(width: 10),
                  Expanded(
                    child: ElevatedButton.icon(
                      onPressed: () => _activateHostelAccess(b),
                      icon: const Icon(Icons.key_rounded, size: 15),
                      label: Text('Password', style: GoogleFonts.dmSans(fontSize: 13, fontWeight: FontWeight.w700)),
                      style: ElevatedButton.styleFrom(
                        backgroundColor: AppTheme.teal,
                        foregroundColor: Colors.white,
                        elevation: 0,
                        padding: const EdgeInsets.symmetric(vertical: 10),
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                      ),
                    ),
                  ),
                ],
                const SizedBox(width: 10),
                IconButton(
                  tooltip: 'Delete booking',
                  onPressed: () => _deleteBooking(b),
                  icon: Icon(Icons.delete_outline_rounded, color: Colors.red.shade700),
                ),
                if (isConfirmed) ...[
                  const SizedBox(width: 10),
                  Expanded(
                    child: ElevatedButton.icon(
                      onPressed: () => _showComplaintDialog(b),
                      icon: const Icon(
                        Icons.report_problem_outlined,
                        size: 15,
                      ),
                      label: Text(
                        'Complaint',
                        style: GoogleFonts.dmSans(
                          fontSize: 13,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      style: ElevatedButton.styleFrom(
                        backgroundColor: AppTheme.tealDeep,
                        foregroundColor: Colors.white,
                        elevation: 0,
                        padding: const EdgeInsets.symmetric(vertical: 10),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(12),
                        ),
                      ),
                    ),
                  ),
                ],
              ],
            ),
          ),
        ],
      ),
    );
  }

  String _money(int value) {
    return value.toString().replaceAllMapped(
          RegExp(r'(\d{1,3})(?=(\d{3})+(?!\d))'),
          (m) => '${m[1]},',
        );
  }

  Widget _detailCol(IconData icon, String label, String value) {
    return Column(
      children: [
        Icon(icon, size: 16, color: WebInk.accent(context)),
        const SizedBox(height: 4),
        Text(
          value,
          style: GoogleFonts.dmSans(
            fontSize: 12,
            fontWeight: FontWeight.w600,
            color: WebInk.primary(context),
          ),
          maxLines: 2,
          overflow: TextOverflow.ellipsis,
          textAlign: TextAlign.center,
        ),
        Text(
          label,
          style: GoogleFonts.dmSans(
            fontSize: 10,
            color: WebInk.muted(context),
          ),
        ),
      ],
    );
  }
}
