import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import '../api.dart';
import '../theme.dart';
import '../utils/file_upload.dart';
import '../utils/validators.dart';
import '../widgets/responsive_shell.dart';
import '../widgets/video_background.dart';
import 'my_bookings_screen.dart';
import '../widgets/web_centered.dart';
import 'hostel_dataset_discovery.dart';
import '../routes.dart';
import '../widgets/web_ink.dart';

/// Booking request: Your Details → Documents (CNIC upload + confirmation) →
/// Booking Requested. There is no stay-duration, room or price step: the
/// request only asks the owner whether a room is available. The student
/// chooses the room later, inside the hostel's student portal.
class BookingScreen extends StatefulWidget {
  final int hostelId;
  final String hostelName;
  final String city;
  final String address;
  final String studentName;
  final String studentPhone;
  final String studentEmail;
  final String studentCnic;
  final String studentUniversity;
  final String studentDepartment;
  final String studentSemester;
  final String studentGender;
  final String studentOccupation;
  final String studentDegree;
  final String parentName;
  final String parentPhone;
  final String parentRelation;
  final String parentCnic;
  final String parentCity;
  final String parentEmail;
  final String secondaryGuardianName;
  final String secondaryGuardianPhone;
  final String secondaryGuardianCnic;
  final String secondaryGuardianRelation;
  final String secondaryGuardianEmail;
  final List<Map<String, String>> extraGuardians;

  const BookingScreen({
    super.key,
    required this.hostelId,
    required this.hostelName,
    required this.city,
    required this.address,
    this.studentName = '',
    this.studentPhone = '',
    this.studentEmail = '',
    this.studentCnic = '',
    this.studentUniversity = '',
    this.studentDepartment = '',
    this.studentSemester = '',
    this.studentGender = '',
    this.studentOccupation = '',
    this.studentDegree = '',
    this.parentName = '',
    this.parentPhone = '',
    this.parentRelation = '',
    this.parentCnic = '',
    this.parentCity = '',
    this.parentEmail = '',
    this.secondaryGuardianName = '',
    this.secondaryGuardianPhone = '',
    this.secondaryGuardianCnic = '',
    this.secondaryGuardianRelation = '',
    this.secondaryGuardianEmail = '',
    this.extraGuardians = const [],
  });

  @override
  State<BookingScreen> createState() => _BookingScreenState();
}

class _BookingScreenState extends State<BookingScreen> with SingleTickerProviderStateMixin {
  // 0 = your details, 1 = documents & confirm, 2 = requested
  int _step = 0;

  final _nameCtrl = TextEditingController();
  final _phoneCtrl = TextEditingController();
  final _cnicCtrl = TextEditingController();
  final _emailCtrl = TextEditingController();
  final _reqCtrl = TextEditingController();
  final Map<TextEditingController, String> _fieldErrors = {};

  List<Map<String, dynamic>> _requirements = [];
  bool _loadingRequirements = true;
  String? _requirementsError;
  final Map<String, PickedUpload> _picked = {};
  String? _picking;

  bool _confirmAccurate = false;
  bool _submitting = false;
  int? _bookingId;
  final Set<String> _uploaded = {};

  late final AnimationController _anim;
  late final Animation<double> _fade;

  @override
  void initState() {
    super.initState();
    _nameCtrl.text = widget.studentName;
    _phoneCtrl.text = widget.studentPhone;
    _cnicCtrl.text = widget.studentCnic;
    _emailCtrl.text = widget.studentEmail;
    _anim = AnimationController(vsync: this, duration: const Duration(milliseconds: 400));
    _fade = CurvedAnimation(parent: _anim, curve: Curves.easeOut);
    _anim.forward();
    _loadRequirements();
  }

  @override
  void dispose() {
    _anim.dispose();
    for (final c in [_nameCtrl, _phoneCtrl, _cnicCtrl, _emailCtrl, _reqCtrl]) {
      c.dispose();
    }
    super.dispose();
  }

  Future<void> _loadRequirements() async {
    setState(() {
      _loadingRequirements = true;
      _requirementsError = null;
    });
    try {
      final rows = await Api().bookingDocumentRequirements(widget.hostelId);
      if (!mounted) return;
      setState(() => _requirements = rows);
    } catch (e) {
      if (mounted) setState(() => _requirementsError = e.toString().replaceFirst('Exception: ', ''));
    } finally {
      if (mounted) setState(() => _loadingRequirements = false);
    }
  }

  bool _isRequired(Map<String, dynamic> r) => r['required'] == true || r['required']?.toString() == 'true';

  bool get _allRequiredPicked =>
      !_loadingRequirements &&
      _requirementsError == null &&
      _requirements.where(_isRequired).every((r) => _picked.containsKey(r['document_code'].toString()));

  bool _validateDetails() {
    final errors = <TextEditingController, String>{};
    void check(TextEditingController c, String? error) {
      if (error != null) errors[c] = error;
    }

    check(_nameCtrl, Validators.personName(_nameCtrl.text, label: 'Full name'));
    check(_phoneCtrl, Validators.phone(_phoneCtrl.text));
    check(_cnicCtrl, Validators.cnic(_cnicCtrl.text));
    check(_emailCtrl, Validators.email(_emailCtrl.text));
    if (_reqCtrl.text.length > 500) errors[_reqCtrl] = 'Keep requirements under 500 characters';
    setState(() => _fieldErrors
      ..clear()
      ..addAll(errors));
    if (errors.isNotEmpty) {
      ScaffoldMessenger.of(context).showSnackBar(_snack('Please correct the highlighted fields'));
    }
    return errors.isEmpty;
  }

  SnackBar _snack(String message, {bool error = true}) => SnackBar(
        content: Text(message, style: GoogleFonts.dmSans()),
        backgroundColor: error ? Colors.red.shade600 : AppTheme.teal,
        behavior: SnackBarBehavior.floating,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
        margin: const EdgeInsets.all(16),
      );

  void _goTo(int step) {
    _anim.reset();
    setState(() => _step = step);
    _anim.forward();
  }

  void _back() {
    if (_step == 1) return _goTo(0);
    if (_step == 2) {
      // Leave the finished request: go back past the booking form to the hostel.
      var popped = 0;
      Navigator.of(context).popUntil((route) => popped++ >= 2 || route.isFirst);
      return;
    }
    Navigator.pop(context);
  }

  Future<void> _pick(Map<String, dynamic> requirement) async {
    final code = requirement['document_code'].toString();
    setState(() => _picking = code);
    try {
      final file = await pickPdfOrImage(title: 'Choose ${requirement['label']}');
      if (file != null && mounted) {
        setState(() {
          _picked[code] = file;
          _uploaded.remove(code);
        });
      }
    } catch (e) {
      if (mounted) ScaffoldMessenger.of(context).showSnackBar(_snack(e.toString().replaceFirst('Exception: ', '')));
    } finally {
      if (mounted) setState(() => _picking = null);
    }
  }

  Future<void> _submit() async {
    setState(() => _submitting = true);
    try {
      if (_bookingId == null) {
        final result = await Api().createBooking(
          widget.hostelId,
          null,
          null,
          application: {
            'student_name': _nameCtrl.text.trim(),
            'student_email': _emailCtrl.text.trim(),
            'student_phone': _phoneCtrl.text.trim(),
            'student_cnic': _cnicCtrl.text.trim(),
            'university': widget.studentUniversity,
            'department': widget.studentDepartment,
            'semester': widget.studentSemester,
            'gender': widget.studentGender.toLowerCase(),
            'occupation': widget.studentOccupation,
            'degree': widget.studentDegree,
            'parent_name': widget.parentName,
            'parent_phone': widget.parentPhone,
            'parent_cnic': widget.parentCnic,
            'parent_relation': widget.parentRelation,
            'parent_city': widget.parentCity,
            'parent_email': widget.parentEmail,
            'secondary_guardian_name': widget.secondaryGuardianName,
            'secondary_guardian_phone': widget.secondaryGuardianPhone,
            'secondary_guardian_cnic': widget.secondaryGuardianCnic,
            'secondary_guardian_relation': widget.secondaryGuardianRelation,
            'secondary_guardian_email': widget.secondaryGuardianEmail,
            'extra_guardians': widget.extraGuardians,
            'special_requirements': _reqCtrl.text.trim(),
          },
        );
        final booking = result['booking'] is Map ? Map<String, dynamic>.from(result['booking'] as Map) : <String, dynamic>{};
        _bookingId = int.tryParse('${booking['id']}');
        if (_bookingId == null) throw Exception('The booking was not created. Please try again.');
      }
      // Upload the chosen documents (only ones not uploaded yet, so a retry
      // after a failed upload doesn't send the request twice).
      for (final entry in _picked.entries) {
        if (_uploaded.contains(entry.key)) continue;
        await Api().uploadBookingDocument(_bookingId!,
            documentCode: entry.key, filename: entry.value.name, contentType: entry.value.contentType, base64: entry.value.base64);
        _uploaded.add(entry.key);
      }
      if (!mounted) return;
      setState(() => _submitting = false);
      _goTo(2);
    } catch (error) {
      if (!mounted) return;
      setState(() => _submitting = false);
      final text = error.toString().replaceFirst('Exception: ', '');
      ScaffoldMessenger.of(context).showSnackBar(_snack(_bookingId == null
          ? 'Booking could not be sent: $text'
          : 'Your request was sent, but a document did not upload: $text. Tap Confirm Booking to try the upload again.'));
    }
  }

  @override
  Widget build(BuildContext context) {
    return ResponsiveShell(
      child: Scaffold(
        backgroundColor: Colors.transparent,
        body: VideoBackground(
          webMaxWidth: WebCentered.page,
          assetPath: 'assets/images/background.mp4',
          overlayOpacity: 0.48,
          tintColor: AppTheme.tealDeep,
          tintOpacity: 0.20,
          cardMargin: const EdgeInsets.all(12),
          cardRadius: 30,
          cardColor: AppTheme.bg.withOpacity(0.97),
          child: Column(
            children: [
              _buildHeader(),
              Expanded(
                child: FadeTransition(
                  opacity: _fade,
                  child: _step == 0 ? _buildDetailsStep() : _step == 1 ? _buildDocumentsStep() : _buildSuccessStep(),
                ),
              ),
              if (_step < 2) _buildBottomBar(),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildHeader() {
    const stepLabels = ['Your Details', 'Documents'];
    return Container(
      decoration: const BoxDecoration(
        gradient: LinearGradient(begin: Alignment.topLeft, end: Alignment.bottomRight, colors: [AppTheme.tealDeep, AppTheme.teal]),
      ),
      child: SafeArea(
        bottom: false,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(16, 12, 16, 18),
          child: Column(children: [
            Row(children: [
              GestureDetector(
                onTap: _back,
                child: Container(
                  width: 38,
                  height: 38,
                  decoration: BoxDecoration(
                    color: Colors.white.withOpacity(0.15),
                    shape: BoxShape.circle,
                    border: Border.all(color: Colors.white.withOpacity(0.3)),
                  ),
                  child: const Icon(Icons.arrow_back_rounded, color: Colors.white, size: 18),
                ),
              ),
              const SizedBox(width: 14),
              Expanded(
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Text('Book Hostel', style: GoogleFonts.dmSans(fontSize: 20, fontWeight: FontWeight.w700, color: Colors.white)),
                  Text(widget.hostelName, style: GoogleFonts.dmSans(fontSize: 12, color: Colors.white60)),
                ]),
              ),
              if (_step < 2)
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 5),
                  decoration: BoxDecoration(color: Colors.white.withOpacity(0.15), borderRadius: BorderRadius.circular(20)),
                  child: Text(stepLabels[_step], style: GoogleFonts.dmSans(color: Colors.white, fontSize: 11, fontWeight: FontWeight.w600)),
                ),
            ]),
            if (_step < 2) ...[
              const SizedBox(height: 14),
              Row(
                children: List.generate(
                  2,
                  (i) => Expanded(
                    child: Container(
                      height: 3,
                      margin: EdgeInsets.only(right: i < 1 ? 6 : 0),
                      decoration: BoxDecoration(
                        color: i <= _step ? AppTheme.tealMint : Colors.white.withOpacity(0.25),
                        borderRadius: BorderRadius.circular(2),
                      ),
                    ),
                  ),
                ),
              ),
            ],
          ]),
        ),
      ),
    );
  }

  Widget _buildDetailsStep() {
    return SingleChildScrollView(
      padding: const EdgeInsets.fromLTRB(16, 18, 16, 16),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        _sectionLabel('Personal Information', Icons.person_rounded),
        const SizedBox(height: 10),
        _field(_nameCtrl, 'Full Name *', Icons.person_outline_rounded, formatters: Validators.nameFormatters),
        const SizedBox(height: 10),
        _field(_phoneCtrl, 'Phone Number * (03XXXXXXXXX)', Icons.phone_rounded, type: TextInputType.phone, formatters: Validators.phoneFormatters),
        const SizedBox(height: 10),
        _field(_cnicCtrl, 'CNIC / B-Form Number * (13 digits)', Icons.credit_card_rounded, type: TextInputType.number, formatters: Validators.cnicFormatters),
        const SizedBox(height: 10),
        _field(_emailCtrl, 'Email Address *', Icons.email_outlined, type: TextInputType.emailAddress),
        const SizedBox(height: 16),
        _sectionLabel('Special Requirements', Icons.notes_rounded),
        const SizedBox(height: 10),
        _field(_reqCtrl, 'Any special requests or requirements...', Icons.notes_rounded, maxLines: 3),
        const SizedBox(height: 16),
        _notice('Your booking request will be sent to the hostel owner. Next, upload your CNIC.'),
        const SizedBox(height: 20),
      ]),
    );
  }

  Widget _buildDocumentsStep() {
    return SingleChildScrollView(
      padding: const EdgeInsets.fromLTRB(16, 18, 16, 16),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        _sectionLabel('Upload your documents', Icons.upload_file_rounded),
        const SizedBox(height: 6),
        Text('PDF, JPG or PNG, up to 5 MB each. The owner checks them before approving your request.',
            style: GoogleFonts.dmSans(fontSize: 12, color: WebInk.muted(context), height: 1.4)),
        const SizedBox(height: 12),
        if (_loadingRequirements)
          const Padding(padding: EdgeInsets.all(24), child: Center(child: CircularProgressIndicator()))
        else if (_requirementsError != null)
          Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text('Could not load the document list: $_requirementsError', style: GoogleFonts.dmSans(fontSize: 13, color: Colors.red.shade700)),
            TextButton(onPressed: _loadRequirements, child: const Text('Try again')),
          ])
        else
          ..._requirements.map(_documentTile),
        if (_allRequiredPicked) ...[
          const SizedBox(height: 10),
          CheckboxListTile(
            value: _confirmAccurate,
            onChanged: (v) => setState(() => _confirmAccurate = v ?? false),
            activeColor: WebInk.accent(context),
            checkColor: ResponsiveShell.isWebPreview(context) ? const Color(0xFF053B3A) : Colors.white,
            side: BorderSide(color: WebInk.secondary(context), width: 1.6),
            controlAffinity: ListTileControlAffinity.leading,
            contentPadding: EdgeInsets.zero,
            dense: true,
            title: Text('I confirm my details are accurate and the documents I uploaded are mine.',
                style: GoogleFonts.dmSans(fontSize: 14, color: WebInk.primary(context))),
          ),
        ],
        const SizedBox(height: 10),
        _notice('The owner will review your request and documents. No payment is taken in the app.'),
        const SizedBox(height: 20),
      ]),
    );
  }

  Widget _documentTile(Map<String, dynamic> requirement) {
    final code = requirement['document_code'].toString();
    final file = _picked[code];
    final required = _isRequired(requirement);
    return Container(
      margin: const EdgeInsets.only(bottom: 10),
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: WebInk.card(context),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: file != null ? AppTheme.teal : WebInk.border(context), width: file != null ? 1 : 0.5),
      ),
      child: Row(children: [
        Icon(file != null ? Icons.check_circle_rounded : Icons.badge_outlined, color: file != null ? WebInk.accent(context) : WebInk.muted(context)),
        const SizedBox(width: 12),
        Expanded(
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text('${requirement['label']}${required ? ' *' : ' (optional)'}',
                style: GoogleFonts.dmSans(fontSize: 14, fontWeight: FontWeight.w700, color: WebInk.primary(context))),
            const SizedBox(height: 2),
            Text(file?.name ?? 'Not chosen yet', maxLines: 1, overflow: TextOverflow.ellipsis,
                style: GoogleFonts.dmSans(fontSize: 12, color: file != null ? WebInk.accent(context) : WebInk.muted(context))),
          ]),
        ),
        const SizedBox(width: 8),
        OutlinedButton(
          onPressed: _picking != null || _submitting ? null : () => _pick(requirement),
          style: OutlinedButton.styleFrom(foregroundColor: WebInk.accent(context), side: BorderSide(color: WebInk.accent(context))),
          child: Text(_picking == code ? 'Opening…' : (file == null ? 'Upload' : 'Change')),
        ),
      ]),
    );
  }

  Widget _buildSuccessStep() {
    return Center(
      child: SingleChildScrollView(
        padding: const EdgeInsets.all(24),
        child: Column(children: [
          TweenAnimationBuilder<double>(
            tween: Tween(begin: 0, end: 1),
            duration: const Duration(milliseconds: 800),
            curve: Curves.elasticOut,
            builder: (_, v, child) => Transform.scale(scale: v, child: child),
            child: Container(
              width: 100,
              height: 100,
              decoration: BoxDecoration(
                color: AppTheme.green,
                shape: BoxShape.circle,
                boxShadow: [BoxShadow(color: AppTheme.green.withOpacity(0.3), blurRadius: 24, spreadRadius: 4)],
              ),
              child: const Icon(Icons.check_rounded, color: Colors.white, size: 50),
            ),
          ),
          const SizedBox(height: 24),
          Text('Booking Requested!', style: GoogleFonts.dmSans(fontSize: 28, fontWeight: FontWeight.w700, color: WebInk.primary(context))),
          const SizedBox(height: 8),
          Text(
            'Your request has been sent to ${widget.hostelName}.\nThe owner will confirm within 24 hours.',
            textAlign: TextAlign.center,
            style: GoogleFonts.dmSans(fontSize: 14, color: WebInk.muted(context), height: 1.5),
          ),
          const SizedBox(height: 20),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 14),
            decoration: BoxDecoration(
              color: WebInk.card(context),
              borderRadius: BorderRadius.circular(16),
              border: Border.all(color: WebInk.border(context), width: 0.5),
            ),
            child: Column(children: [
              Text('Booking Reference', style: GoogleFonts.dmSans(fontSize: 12, color: WebInk.muted(context))),
              const SizedBox(height: 4),
              Text('${_bookingId ?? ''}', style: GoogleFonts.dmSans(fontSize: 22, fontWeight: FontWeight.w700, color: WebInk.accent(context))),
            ]),
          ),
          const SizedBox(height: 28),
          SizedBox(
            width: ResponsiveShell.isWebPreview(context) ? 360 : double.infinity,
            height: 52,
            child: ElevatedButton.icon(
              onPressed: () => Navigator.push(context, MaterialPageRoute(builder: (_) => const MyBookingsScreen())),
              style: ElevatedButton.styleFrom(
                backgroundColor: AppTheme.teal,
                foregroundColor: Colors.white,
                elevation: 0,
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
              ),
              icon: const Icon(Icons.hotel_rounded, size: 18),
              label: Text('View My Bookings', style: GoogleFonts.dmSans(fontSize: 16, fontWeight: FontWeight.w600)),
            ),
          ),
          // 10.26: keep looking for hostels, or sign out.
          const SizedBox(height: 12),
          SizedBox(
            width: ResponsiveShell.isWebPreview(context) ? 360 : double.infinity,
            height: 50,
            child: OutlinedButton.icon(
              onPressed: () => Navigator.of(context).pushAndRemoveUntil(
                MaterialPageRoute(builder: (_) => const HostelDatasetDiscovery(initialLat: 33.6844, initialLng: 73.0479, locationEnabled: false)),
                (_) => false,
              ),
              style: OutlinedButton.styleFrom(
                foregroundColor: WebInk.accent(context),
                side: BorderSide(color: WebInk.accent(context).withOpacity(.7)),
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
              ),
              icon: const Icon(Icons.travel_explore_rounded, size: 18),
              label: Text('Continue searching for hostels', style: GoogleFonts.dmSans(fontSize: 15, fontWeight: FontWeight.w600)),
            ),
          ),
          const SizedBox(height: 12),
          SizedBox(
            width: ResponsiveShell.isWebPreview(context) ? 360 : double.infinity,
            height: 50,
            child: TextButton.icon(
              onPressed: () async {
                await Api().logout();
                if (context.mounted) Navigator.of(context).pushNamedAndRemoveUntil(Routes.login, (_) => false);
              },
              style: TextButton.styleFrom(foregroundColor: WebInk.secondary(context)),
              icon: const Icon(Icons.logout_rounded, size: 18),
              label: Text('Log out', style: GoogleFonts.dmSans(fontSize: 15, fontWeight: FontWeight.w600)),
            ),
          ),
        ]),
      ),
    );
  }

  Widget _buildBottomBar() {
    final onDocuments = _step == 1;
    final enabled = !_submitting && (!onDocuments || (_allRequiredPicked && _confirmAccurate));
    return Container(
      padding: EdgeInsets.fromLTRB(16, 12, 16, 12 + MediaQuery.of(context).padding.bottom),
      decoration: ResponsiveShell.isWebPreview(context) ? null : BoxDecoration(
        color: WebInk.card(context),
        border: Border(top: BorderSide(color: WebInk.border(context), width: 0.5)),
        boxShadow: [BoxShadow(color: Colors.black.withOpacity(0.06), blurRadius: 10, offset: const Offset(0, -2))],
      ),
      child: SizedBox(
        width: double.infinity,
        height: 52,
        child: ElevatedButton(
          onPressed: !enabled
              ? null
              : onDocuments
                  ? _submit
                  : () {
                      if (_validateDetails()) _goTo(1);
                    },
          style: ElevatedButton.styleFrom(
            backgroundColor: AppTheme.teal,
            foregroundColor: Colors.white,
            elevation: 0,
            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
          ),
          child: _submitting
              ? const SizedBox(width: 20, height: 20, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white))
              : Row(mainAxisAlignment: MainAxisAlignment.center, children: [
                  Text(onDocuments ? 'Confirm Booking' : 'Next: Documents', style: GoogleFonts.dmSans(fontSize: 16, fontWeight: FontWeight.w600)),
                  const SizedBox(width: 10),
                  Container(
                    width: 26,
                    height: 26,
                    decoration: BoxDecoration(color: Colors.white.withOpacity(0.2), shape: BoxShape.circle),
                    child: Icon(onDocuments ? Icons.check_circle_rounded : Icons.arrow_forward_rounded, size: 14),
                  ),
                ]),
        ),
      ),
    );
  }

  Widget _notice(String text) => Container(
        padding: const EdgeInsets.all(13),
        decoration: BoxDecoration(
          color: AppTheme.teal.withOpacity(0.05),
          borderRadius: BorderRadius.circular(12),
          border: const Border(left: BorderSide(color: AppTheme.teal, width: 3)),
        ),
        child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Icon(Icons.info_outline_rounded, color: WebInk.accent(context), size: 16),
          const SizedBox(width: 10),
          Expanded(child: Text(text, style: GoogleFonts.dmSans(fontSize: 13, color: WebInk.secondary(context), height: 1.4))),
        ]),
      );

  Widget _sectionLabel(String text, IconData icon) => Row(children: [
        Icon(icon, size: 14, color: WebInk.accent(context)),
        const SizedBox(width: 7),
        Text(text, style: GoogleFonts.dmSans(fontSize: 14, fontWeight: FontWeight.w700, color: WebInk.primary(context))),
      ]);

  Widget _field(
    TextEditingController ctrl,
    String hint,
    IconData icon, {
    TextInputType? type,
    int maxLines = 1,
    List<TextInputFormatter>? formatters,
  }) {
    final error = _fieldErrors[ctrl];
    OutlineInputBorder border(Color color, [double width = 1]) =>
        OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: BorderSide(color: color, width: width));
    return TextField(
      controller: ctrl,
      keyboardType: type,
      maxLines: maxLines,
      inputFormatters: formatters,
      onChanged: (_) {
        if (_fieldErrors.containsKey(ctrl)) setState(() => _fieldErrors.remove(ctrl));
      },
      style: GoogleFonts.dmSans(fontSize: 14, color: WebInk.primary(context)),
      decoration: InputDecoration(
        filled: true,
        fillColor: WebInk.card(context),
        hintText: hint,
        hintStyle: GoogleFonts.dmSans(color: WebInk.muted(context), fontSize: 13),
        prefixIcon: Icon(icon, size: 18, color: WebInk.muted(context)),
        errorText: error,
        errorStyle: GoogleFonts.dmSans(fontSize: 10, color: Colors.red.shade700),
        border: border(error == null ? WebInk.border(context) : Colors.red.shade400),
        enabledBorder: border(error == null ? WebInk.border(context) : Colors.red.shade400),
        focusedBorder: border(error == null ? AppTheme.teal : Colors.red.shade600, 1.4),
        contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
      ),
    );
  }
}
