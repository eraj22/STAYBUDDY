import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../api.dart';
import '../utils/file_upload.dart';

const _mint = Color(0xFF7FE7D2);

String _uploadedOn(dynamic value) {
  final date = DateTime.tryParse(value?.toString() ?? '')?.toLocal();
  if (date == null) return 'Uploaded';
  const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  return 'Uploaded ${date.day} ${months[date.month - 1]} ${date.year}';
}

/// Shows a CNIC picture loaded with the user's login (it is never public).
Future<void> showCnicImageDialog(BuildContext context, String title, Future<Uint8List> Function() load) {
  return showDialog<void>(
    context: context,
    builder: (dialogContext) => Dialog(
      insetPadding: const EdgeInsets.all(20),
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 560, maxHeight: 620),
        child: Padding(
          padding: const EdgeInsets.fromLTRB(18, 14, 8, 16),
          child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            Row(children: [
              Expanded(child: Text(title, style: GoogleFonts.dmSans(fontSize: 16, fontWeight: FontWeight.w800))),
              IconButton(tooltip: 'Close', onPressed: () => Navigator.pop(dialogContext), icon: const Icon(Icons.close_rounded)),
            ]),
            const SizedBox(height: 8),
            Flexible(
              child: Padding(
                padding: const EdgeInsets.only(right: 10),
                child: FutureBuilder<Uint8List>(
                  future: load(),
                  builder: (_, snap) {
                    if (snap.connectionState != ConnectionState.done) {
                      return const SizedBox(height: 200, child: Center(child: CircularProgressIndicator()));
                    }
                    if (snap.hasError || snap.data == null) {
                      return SizedBox(
                        height: 120,
                        child: Center(child: Text(snap.error?.toString().replaceFirst('Exception: ', '') ?? 'Could not load the picture.', textAlign: TextAlign.center)),
                      );
                    }
                    return InteractiveViewer(
                      maxScale: 4,
                      child: ClipRRect(borderRadius: BorderRadius.circular(12), child: Image.memory(snap.data!, fit: BoxFit.contain)),
                    );
                  },
                ),
              ),
            ),
          ]),
        ),
      ),
    ),
  );
}

/// "Upload Your CNIC" card for a student or parent's own account.
class MyCnicUploadCard extends StatefulWidget {
  /// Light text for the dark teal portals; dark text on light cards.
  final bool dark;
  const MyCnicUploadCard({super.key, this.dark = true});

  @override
  State<MyCnicUploadCard> createState() => _MyCnicUploadCardState();
}

class _MyCnicUploadCardState extends State<MyCnicUploadCard> {
  Map<String, dynamic>? _document;
  bool _loading = true;
  bool _uploading = false;
  String? _error;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final document = await Api().myCnicDocument();
      if (mounted) setState(() { _document = document; _error = null; _loading = false; });
    } catch (e) {
      if (mounted) setState(() { _error = e.toString().replaceFirst('Exception: ', ''); _loading = false; });
    }
  }

  Future<void> _upload() async {
    final messenger = ScaffoldMessenger.of(context);
    try {
      final file = await pickPdfOrImage(title: 'Choose a picture of your CNIC', imagesOnly: true);
      if (file == null) return;
      setState(() => _uploading = true);
      final document = await Api().uploadMyCnicDocument(filename: file.name, contentType: file.contentType, base64: file.base64);
      if (!mounted) return;
      setState(() { _document = document; _uploading = false; });
      messenger.showSnackBar(const SnackBar(content: Text('Your CNIC picture was uploaded.')));
    } catch (e) {
      if (mounted) setState(() => _uploading = false);
      messenger.showSnackBar(SnackBar(content: Text(e.toString().replaceFirst('Exception: ', ''))));
    }
  }

  @override
  Widget build(BuildContext context) {
    final uploaded = _document?['uploaded'] == true;
    final primary = widget.dark ? Colors.white : const Color(0xFF0B3B3A);
    final muted = widget.dark ? Colors.white.withOpacity(0.62) : const Color(0xFF5B6B6A);
    final accent = widget.dark ? _mint : const Color(0xFF0F766E);
    final status = _loading
        ? 'Checking…'
        : _error != null
            ? 'Could not check: $_error'
            : uploaded
                ? _uploadedOn(_document?['uploaded_at'])
                : 'Not uploaded yet. JPG or PNG, up to 5 MB.';
    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: widget.dark ? Colors.white.withOpacity(0.06) : Colors.white,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: uploaded ? accent.withOpacity(0.7) : (widget.dark ? Colors.white24 : const Color(0xFFD5E2E0))),
      ),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Row(children: [
          Icon(uploaded ? Icons.verified_rounded : Icons.badge_outlined, color: accent),
          const SizedBox(width: 10),
          Expanded(
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text('CNIC picture', style: GoogleFonts.dmSans(fontSize: 14, fontWeight: FontWeight.w800, color: primary)),
              const SizedBox(height: 2),
              Text(status, style: GoogleFonts.dmSans(fontSize: 12, color: uploaded ? accent : muted)),
            ]),
          ),
        ]),
        const SizedBox(height: 10),
        Wrap(spacing: 8, runSpacing: 8, children: [
          FilledButton.icon(
            onPressed: _loading || _uploading ? null : _upload,
            style: FilledButton.styleFrom(backgroundColor: accent, foregroundColor: widget.dark ? const Color(0xFF053B3A) : Colors.white),
            icon: _uploading
                ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2))
                : const Icon(Icons.upload_rounded, size: 18),
            label: Text(_uploading ? 'Uploading…' : uploaded ? 'Replace CNIC' : 'Upload Your CNIC'),
          ),
          if (uploaded)
            OutlinedButton.icon(
              onPressed: () => showCnicImageDialog(context, 'Your CNIC', () => Api().myCnicDocumentFile()),
              style: OutlinedButton.styleFrom(foregroundColor: accent, side: BorderSide(color: accent)),
              icon: const Icon(Icons.visibility_outlined, size: 18),
              label: const Text('View'),
            ),
        ]),
        const SizedBox(height: 6),
        Text('Only you and your hostel\'s owner and warden can see it.', style: GoogleFonts.dmSans(fontSize: 11, color: muted)),
      ]),
    );
  }
}

/// Owner/warden view: the student's CNIC picture and each linked parent's.
class StaffCnicDocumentsPanel extends StatefulWidget {
  final int studentId;
  final bool dark;
  const StaffCnicDocumentsPanel({super.key, required this.studentId, this.dark = true});

  @override
  State<StaffCnicDocumentsPanel> createState() => _StaffCnicDocumentsPanelState();
}

class _StaffCnicDocumentsPanelState extends State<StaffCnicDocumentsPanel> {
  late Future<Map<String, dynamic>> _future;

  @override
  void initState() {
    super.initState();
    _future = Api().staffStudentCnicDocuments(widget.studentId);
  }

  Widget _row(Map<String, dynamic> person, String role) {
    final uploaded = person['uploaded'] == true;
    final userId = int.tryParse('${person['user_id']}');
    final name = person['name']?.toString() ?? role;
    final primary = widget.dark ? Colors.white : const Color(0xFF0B3B3A);
    final muted = widget.dark ? Colors.white.withOpacity(0.6) : const Color(0xFF5B6B6A);
    final accent = widget.dark ? _mint : const Color(0xFF0F766E);
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 8),
      child: Row(children: [
        Icon(uploaded ? Icons.badge_rounded : Icons.badge_outlined, color: uploaded ? accent : muted, size: 22),
        const SizedBox(width: 10),
        Expanded(
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text('$role CNIC', style: GoogleFonts.dmSans(fontSize: 11, color: muted)),
            Text(name, maxLines: 1, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(fontSize: 13, fontWeight: FontWeight.w700, color: primary)),
            Text(uploaded ? _uploadedOn(person['uploaded_at']) : 'Not uploaded yet', style: GoogleFonts.dmSans(fontSize: 11, color: uploaded ? accent : muted)),
          ]),
        ),
        if (uploaded && userId != null)
          TextButton.icon(
            onPressed: () => showCnicImageDialog(context, '$name — CNIC', () => Api().staffCnicDocumentFile(widget.studentId, userId)),
            style: TextButton.styleFrom(foregroundColor: accent),
            icon: const Icon(Icons.visibility_outlined, size: 18),
            label: const Text('View'),
          ),
      ]),
    );
  }

  @override
  Widget build(BuildContext context) {
    final muted = widget.dark ? Colors.white.withOpacity(0.6) : const Color(0xFF5B6B6A);
    return FutureBuilder<Map<String, dynamic>>(
      future: _future,
      builder: (_, snap) {
        if (snap.connectionState != ConnectionState.done) {
          return const Padding(padding: EdgeInsets.all(16), child: Center(child: CircularProgressIndicator()));
        }
        if (snap.hasError || snap.data == null) {
          return Padding(
            padding: const EdgeInsets.all(12),
            child: Text('Could not load CNIC pictures: ${snap.error.toString().replaceFirst('Exception: ', '')}', style: GoogleFonts.dmSans(fontSize: 12, color: muted)),
          );
        }
        final data = snap.data!;
        final student = data['student'] is Map ? Map<String, dynamic>.from(data['student'] as Map) : <String, dynamic>{};
        final parents = (data['parents'] is List ? data['parents'] as List : const [])
            .whereType<Map>()
            .map((p) => Map<String, dynamic>.from(p))
            .toList();
        return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          _row(student, 'Resident'),
          if (parents.isEmpty)
            Padding(
              padding: const EdgeInsets.symmetric(vertical: 8),
              child: Text('No guardian account is linked yet, so there is no guardian CNIC.', style: GoogleFonts.dmSans(fontSize: 12, color: muted)),
            )
          else
            ...parents.map((p) => _row(p, (p['relation']?.toString().trim().isNotEmpty ?? false) ? 'Guardian (${p['relation']})' : 'Parent')),
        ]);
      },
    );
  }
}
