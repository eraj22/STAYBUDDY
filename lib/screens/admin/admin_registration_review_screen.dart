import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:printing/printing.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';
import '../student_features/photo_gallery.dart';

/// Full review of a hostel registration application (A-1): owner, hostel,
/// photos, documents, checklist, AI score and every admin decision action.
class AdminRegistrationReviewScreen extends StatefulWidget {
  final int applicationId;
  const AdminRegistrationReviewScreen({super.key, required this.applicationId});

  @override
  State<AdminRegistrationReviewScreen> createState() => _AdminRegistrationReviewScreenState();
}

class _AdminRegistrationReviewScreenState extends State<AdminRegistrationReviewScreen> {
  final _view = GlobalKey<AsyncViewState<Map<String, dynamic>>>();
  final _api = Api();
  int get _id => widget.applicationId;

  Future<void> _reload() async => _view.currentState?.reload();

  Future<void> _act(Future<void> Function() action, String success) async {
    final ok = await runAction(context, action, success: success);
    if (ok) await _reload();
  }

  // ---- decisions -----------------------------------------------------------

  Future<void> _approve() async {
    final yes = await confirmDialog(context, title: 'Approve hostel?', message: 'The hostel will be published and visible to students. The owner is notified.', confirm: 'Approve');
    if (yes) await _act(() => _api.adminDecide(_id, 'approved'), 'Hostel approved and published');
  }

  Future<void> _approveWithConditions() async {
    final conditions = await showDialog<List<(String, DateTime)>>(context: context, builder: (_) => const _ConditionsDialog());
    if (conditions == null || conditions.isEmpty) return;
    await _act(() async {
      for (final c in conditions) {
        await _api.adminAddCondition(_id, c.$1, c.$2);
      }
      await _api.adminDecide(_id, 'conditionally_approved', reason: '${conditions.length} condition(s) must be completed by their due dates');
    }, 'Approved with ${conditions.length} condition(s)');
  }

  Future<void> _reject() async {
    final reason = await promptText(context, title: 'Reject registration', hint: 'Reason shared with the owner', confirm: 'Reject');
    if (reason != null) await _act(() => _api.adminDecide(_id, 'rejected', reason: reason), 'Registration rejected');
  }

  Future<void> _requestInfo() async {
    final details = await promptText(context, title: 'Request more information', hint: 'What should the owner provide?', confirm: 'Next');
    if (details == null || !mounted) return;
    final due = await pickDateTime(context, initial: DateTime.now().add(const Duration(days: 5)), withTime: false);
    if (due == null) return;
    await _act(() => _api.adminRequestInformation(_id, details, due), 'Information requested from owner');
  }

  Future<void> _scheduleInspection() async {
    final result = await showDialog<(String, DateTime, List<String>)>(context: context, builder: (_) => const _InspectionDialog());
    if (result == null) return;
    await _act(() => _api.adminScheduleInspection(_id, priority: result.$1, scheduledFor: result.$2, scope: result.$3), 'Field inspection scheduled');
  }

  Future<void> _addNote() async {
    final note = await promptText(context, title: 'Internal note', hint: 'Only visible to admins', maxLines: 4);
    if (note != null) await _act(() => _api.adminAddNote(_id, note), 'Note saved');
  }

  // ---- documents & checklist ---------------------------------------------

  Future<void> _openDocument(Map<String, dynamic> doc) async {
    final id = asInt(doc['id']);
    if (id == null) return;
    try {
      final bytes = await _api.downloadVerificationDocument(id);
      final type = doc['content_type']?.toString() ?? '';
      final name = doc['original_filename']?.toString() ?? 'document-$id';
      if (!mounted) return;
      if (type.startsWith('image/')) {
        await showDialog(
          context: context,
          builder: (ctx) => Dialog(child: Column(mainAxisSize: MainAxisSize.min, children: [
            Flexible(child: InteractiveViewer(child: Image.memory(bytes))),
            TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Close')),
          ])),
        );
      } else {
        await Printing.sharePdf(bytes: bytes, filename: name);
      }
    } catch (e) {
      if (mounted) showSnack(context, errorText(e), error: true);
    }
  }

  Future<void> _reviewDocument(Map<String, dynamic> doc, String status) async {
    String note = '';
    if (status == 'rejected') {
      final n = await promptText(context, title: 'Reject document', hint: 'Why is this document not acceptable?');
      if (n == null) return;
      note = n;
    }
    await _act(() => _api.adminReviewDocument(asInt(doc['id'])!, status, note), 'Document ${status == 'accepted' ? 'accepted' : 'rejected'}');
  }

  /// Monthly rent per room type, e.g. "Rent · 1 Seater: PKR 25,000".
  List<Widget> _rentRows(Map<String, dynamic> rooms) {
    final types = (rooms['by_type'] is List ? rooms['by_type'] as List : const [])
        .whereType<Map>()
        .toList();
    String pkr(dynamic v) {
      final n = num.tryParse('${v ?? ''}');
      if (n == null) return '—';
      final digits = n.round().toString().replaceAllMapped(RegExp(r'\B(?=(\d{3})+(?!\d))'), (_) => ',');
      return 'PKR $digits';
    }
    if (types.isEmpty) return [const KeyValueRow('Rent', 'No rooms added yet')];
    return [
      for (final t in types)
        KeyValueRow(
          'Rent · ${t['room_type'] ?? 'Room'}',
          t['min_rent'] == t['max_rent'] ? pkr(t['min_rent']) : '${pkr(t['min_rent'])} – ${pkr(t['max_rent'])}',
        ),
    ];
  }

  /// Hostel phone/email, or the owner's when the hostel has none.
  String _contactText(Map<String, dynamic> hostel, Map<String, dynamic> owner) {
    String pick(dynamic a, dynamic b) => (a?.toString().trim().isNotEmpty ?? false) ? a.toString() : (b?.toString() ?? '');
    final phone = pick(hostel['contact_phone'], owner['phone']);
    final email = pick(hostel['contact_email'], owner['email']);
    final parts = [phone, email].where((p) => p.trim().isNotEmpty).toList();
    return parts.isEmpty ? 'Not provided' : parts.join('  ·  ');
  }

  /// Turns "Key: value" lines from the registration summary into neat rows.
  List<Widget> _descriptionRows(String description) {
    final widgets = <Widget>[];
    for (final raw in description.split(RegExp(r'\r?\n'))) {
      final line = raw.trim();
      if (line.isEmpty) continue;
      final i = line.indexOf(': ');
      if (i > 0 && i < 40) {
        widgets.add(KeyValueRow(line.substring(0, i), line.substring(i + 2)));
      } else {
        widgets.add(Padding(
          padding: const EdgeInsets.symmetric(vertical: 3),
          child: Text(line, style: GoogleFonts.dmSans(fontSize: 13, color: FX.sub)),
        ));
      }
    }
    return widgets;
  }

  /// Document types (uploaded by the owner) that support each checklist item.
  static const _checklistDocTypes = <String, List<String>>{
    'owner_identity': ['owner_identity', 'owner_cnic', 'cnic'],
    'ownership_proof': ['ownership_proof', 'ownership_deed', 'lease', 'lease_agreement'],
    'fire_safety': ['fire_safety', 'fire_safety_certificate'],
    'building_safety': ['building_safety', 'building_approval'],
    'sanitation': ['sanitation', 'sanitation_photos'],
  };

  /// Shows the owner's documents for one checklist item so the admin can
  /// open them before choosing Pass, Fail or Waive.
  Future<void> _openChecklistEvidence(Map<String, dynamic> item, List<Map<String, dynamic>> docs) async {
    final code = item['item_code']?.toString() ?? '';
    final types = _checklistDocTypes[code] ?? const <String>[];
    final related = docs.where((d) => types.contains(d['document_type']?.toString())).toList();
    await showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(item['label']?.toString() ?? 'Checklist item'),
        content: SizedBox(
          width: 360,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              if (code == 'photos_match')
                const Text('Compare the listing photos, rooms, rent and map location above with the documents and inspection.')
              else if (related.isEmpty) ...[
                const Text('The owner has not uploaded a document for this item yet.'),
                const SizedBox(height: 10),
                TextButton.icon(
                  onPressed: () {
                    Navigator.pop(ctx);
                    _requestInfo();
                  },
                  icon: const Icon(Icons.help_outline_rounded, size: 18),
                  label: const Text('Request more info'),
                ),
              ] else
                ...related.map((d) => ListTile(
                      contentPadding: EdgeInsets.zero,
                      leading: Icon(
                        d['content_type'].toString().contains('pdf') ? Icons.picture_as_pdf_rounded : Icons.image_rounded,
                        color: FX.accent,
                      ),
                      title: Text(d['original_filename']?.toString() ?? titleCase(d['document_type']),
                          style: const TextStyle(color: Colors.white)),
                      subtitle: Text('Document ${d['verification_status'] ?? 'pending'}',
                          style: const TextStyle(color: FX.sub)),
                      trailing: TextButton(onPressed: () => _openDocument(d), child: const Text('Open')),
                    )),
            ],
          ),
        ),
        actions: [TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Close'))],
      ),
    );
  }

  Future<void> _reviewChecklist(Map<String, dynamic> item, String status) async {
    String note = 'Verified by admin';
    if (status != 'passed') {
      final n = await promptText(context, title: '${titleCase(status)}: ${item['label']}', hint: 'Note (required)');
      if (n == null) return;
      note = n;
    }
    await _act(() => _api.adminReviewChecklistItem(_id, asInt(item['id'])!, status, note), 'Checklist updated');
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Review application #$_id',
      actions: [IconButton(onPressed: _addNote, tooltip: 'Internal note', icon: const Icon(Icons.sticky_note_2_outlined))],
      body: AsyncView<Map<String, dynamic>>(
        key: _view,
        loader: () => _api.adminRegistration(_id),
        builder: (context, data, reload) => _buildBody(data),
      ),
    );
  }

  Widget _buildBody(Map<String, dynamic> data) {
    final app = _api.mapOf(data['application']);
    final owner = _api.mapOf(data['owner']);
    final hostel = _api.mapOf(data['hostel']);
    final rooms = _api.mapOf(data['room_summary']);
    final docs = _api.listOf(data['documents']);
    final checklist = _api.listOf(data['checklist']);
    final conditions = _api.listOf(data['conditions']);
    final requests = _api.listOf(data['information_requests']);
    final inspections = _api.listOf(data['inspections']);
    final notes = _api.listOf(data['notes']);
    final events = _api.listOf(data['events']);
    final score = _api.mapOf(data['ai_score']);
    final photos = mediaUrls(hostel['media']);
    final status = app['status']?.toString() ?? '';
    final decided = ['approved', 'rejected', 'withdrawn'].contains(status);
    final amenities = (hostel['amenities'] is List) ? (hostel['amenities'] as List).map((e) => e.toString()).toList() : <String>[];

    return ListView(
      padding: const EdgeInsets.fromLTRB(16, 0, 16, 32),
      physics: const AlwaysScrollableScrollPhysics(),
      children: [
        // Header
        FeatureCard(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(children: [
                Expanded(child: Text(hostel['name']?.toString() ?? 'Hostel', style: GoogleFonts.dmSans(fontSize: 20, fontWeight: FontWeight.w800))),
                StatusChip(status),
              ]),
              const SizedBox(height: 4),
              Text('${hostel['address'] ?? ''}, ${hostel['city'] ?? ''}', style: GoogleFonts.dmSans(color: FX.sub)),
              const SizedBox(height: 10),
              if (photos.isNotEmpty)
                SizedBox(
                  height: 120,
                  child: ListView.separated(
                    scrollDirection: Axis.horizontal,
                    itemCount: photos.length,
                    separatorBuilder: (_, _) => const SizedBox(width: 8),
                    itemBuilder: (context, i) => GestureDetector(
                      onTap: () => Navigator.push(context, MaterialPageRoute(builder: (_) => FullscreenGallery(urls: photos, initialIndex: i))),
                      child: NetworkPhoto(photos[i], width: 170, height: 120),
                    ),
                  ),
                )
              else
                const Text('No photos uploaded.'),
            ],
          ),
        ),

        // AI score
        _AiScoreCard(score: score),

        const SectionTitle('Owner'),
        FeatureCard(
          child: Column(children: [
            KeyValueRow('Name', owner['name']?.toString() ?? '—'),
            KeyValueRow('Email', owner['email']?.toString() ?? '—'),
            KeyValueRow('Phone', owner['phone']?.toString() ?? '—'),
            KeyValueRow('Account', titleCase(owner['account_status'])),
            KeyValueRow('Member since', fmtDate(owner['created_at'])),
          ]),
        ),

        const SectionTitle('Hostel details'),
        FeatureCard(
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            KeyValueRow('Type', titleCase(hostel['hostel_type'])),
            KeyValueRow('Near', (hostel['university']?.toString().trim().isNotEmpty ?? false) ? hostel['university'].toString() : 'Not specified'),
            KeyValueRow('Area', hostel['area']?.toString() ?? '—'),
            KeyValueRow('Capacity', '${hostel['total_capacity'] ?? '—'} beds'),
            KeyValueRow('Rooms on file', '${rooms['rooms'] ?? 0} rooms, ${rooms['beds'] ?? 0} beds'),
            ..._rentRows(rooms),
            KeyValueRow('Map location', hostel['latitude'] == null ? 'Not set' : '${hostel['latitude']}, ${hostel['longitude']}'),
            KeyValueRow('Contact', _contactText(hostel, owner)),
            KeyValueRow('Submitted', fmtDate(app['submitted_at'] ?? app['created_at'], time: true)),
            if ((hostel['description'] ?? '').toString().isNotEmpty) ...[
              const SizedBox(height: 10),
              Text('More details', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700)),
              const SizedBox(height: 4),
              ..._descriptionRows(hostel['description'].toString()),
            ],
            if (amenities.isNotEmpty) ...[
              const SizedBox(height: 8),
              Wrap(spacing: 6, runSpacing: 6, children: amenities.map((a) => Chip(label: Text(titleCase(a)), visualDensity: VisualDensity.compact)).toList()),
            ],
          ]),
        ),

        SectionTitle('Documents (${docs.length})'),
        if (docs.isEmpty) const FeatureCard(child: Text('No documents uploaded yet.')),
        ...docs.map((d) => FeatureCard(
              padding: const EdgeInsets.all(12),
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Row(children: [
                  Icon(d['content_type'].toString().contains('pdf') ? Icons.picture_as_pdf_rounded : Icons.image_rounded, color: FX.accent),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                      Text(titleCase(d['document_type']), style: GoogleFonts.dmSans(fontWeight: FontWeight.w700)),
                      Text('${d['original_filename'] ?? ''} • ${((asInt(d['byte_size']) ?? 0) / 1024).toStringAsFixed(1)} KB',
                          style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
                    ]),
                  ),
                  StatusChip(d['verification_status']?.toString() ?? 'pending'),
                ]),
                if ((d['review_note'] ?? '').toString().isNotEmpty)
                  Padding(padding: const EdgeInsets.only(top: 6), child: Text('Note: ${d['review_note']}', style: GoogleFonts.dmSans(fontSize: 12))),
                Wrap(spacing: 4, children: [
                  TextButton.icon(onPressed: () => _openDocument(d), icon: const Icon(Icons.download_rounded, size: 18), label: const Text('View / download')),
                  if (d['verification_status'] != 'accepted')
                    TextButton.icon(onPressed: () => _reviewDocument(d, 'accepted'), icon: const Icon(Icons.check_rounded, size: 18), label: const Text('Accept')),
                  if (d['verification_status'] != 'rejected')
                    TextButton.icon(
                        onPressed: () => _reviewDocument(d, 'rejected'),
                        style: TextButton.styleFrom(foregroundColor: FX.danger),
                        icon: const Icon(Icons.close_rounded, size: 18),
                        label: const Text('Reject')),
                ]),
              ]),
            )),

        SectionTitle('Compliance checklist (${checklist.where((c) => c['status'] == 'passed' || c['status'] == 'waived').length}/${checklist.length})'),
        ...checklist.map((c) => FeatureCard(
              padding: const EdgeInsets.fromLTRB(12, 10, 8, 6),
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Row(children: [
                  Expanded(child: Text(c['label']?.toString() ?? '', style: GoogleFonts.dmSans(fontWeight: FontWeight.w600))),
                  // Not reviewed yet: a real "Open" button that shows the owner's
                  // documents for this item. After review: the result label.
                  if ((c['status']?.toString() ?? 'open') == 'open')
                    OutlinedButton.icon(
                      onPressed: () => _openChecklistEvidence(c, docs.whereType<Map>().map((d) => Map<String, dynamic>.from(d)).toList()),
                      icon: const Icon(Icons.folder_open_rounded, size: 16),
                      label: const Text('Open'),
                      style: OutlinedButton.styleFrom(visualDensity: VisualDensity.compact),
                    )
                  else
                    StatusChip(c['status'].toString()),
                ]),
                if ((c['review_note'] ?? '').toString().isNotEmpty)
                  Text(c['review_note'].toString(), style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
                Row(children: [
                  TextButton(onPressed: () => _reviewChecklist(c, 'passed'), child: const Text('Pass')),
                  TextButton(onPressed: () => _reviewChecklist(c, 'failed'), style: TextButton.styleFrom(foregroundColor: FX.danger), child: const Text('Fail')),
                  TextButton(onPressed: () => _reviewChecklist(c, 'waived'), style: TextButton.styleFrom(foregroundColor: FX.warn), child: const Text('Waive')),
                ]),
              ]),
            )),

        if (conditions.isNotEmpty) ...[
          const SectionTitle('Approval conditions'),
          ...conditions.map((c) => FeatureCard(
                padding: const EdgeInsets.all(12),
                child: Row(children: [
                  Expanded(child: Text('${c['requirement']}\nDue ${fmtDate(c['due_at'])}', style: GoogleFonts.dmSans(fontSize: 13))),
                  StatusChip(c['status']?.toString() ?? 'open'),
                ]),
              )),
        ],
        if (requests.isNotEmpty) ...[
          const SectionTitle('Information requests'),
          ...requests.map((r) => FeatureCard(
                padding: const EdgeInsets.all(12),
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Row(children: [Expanded(child: Text(r['details']?.toString() ?? '')), StatusChip(r['status']?.toString() ?? 'open')]),
                  Text('Due ${fmtDate(r['due_at'])}${r['response_note'] != null ? '\nOwner: ${r['response_note']}' : ''}',
                      style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
                ]),
              )),
        ],
        if (inspections.isNotEmpty) ...[
          const SectionTitle('Field inspections'),
          ...inspections.map((i) => FeatureCard(
                padding: const EdgeInsets.all(12),
                child: Row(children: [
                  const Icon(Icons.event_rounded, color: FX.accent),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text('${fmtDate(i['scheduled_for'], time: true)} • ${titleCase(i['priority'])} priority\nScope: ${(i['scope'] is List) ? (i['scope'] as List).map(titleCase).join(', ') : '—'}',
                        style: GoogleFonts.dmSans(fontSize: 13)),
                  ),
                  StatusChip(i['outcome']?.toString() ?? 'scheduled'),
                ]),
              )),
        ],

        SectionTitle('Internal notes (${notes.length})', trailing: TextButton.icon(onPressed: _addNote, icon: const Icon(Icons.add, size: 18), label: const Text('Add'))),
        if (notes.isEmpty) const FeatureCard(child: Text('No internal notes yet.')),
        ...notes.map((n) => FeatureCard(
              padding: const EdgeInsets.all(12),
              color: FX.warnTint,
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text((n['details'] is Map ? n['details']['note'] : '')?.toString() ?? ''),
                const SizedBox(height: 4),
                Text('${n['actor_name'] ?? 'Admin'} • ${fmtDate(n['created_at'], time: true)}', style: GoogleFonts.dmSans(fontSize: 11.5, color: FX.muted)),
              ]),
            )),

        const SectionTitle('Timeline'),
        FeatureCard(
          child: Column(
            children: events
                .map((e) => ListTile(
                      dense: true,
                      contentPadding: EdgeInsets.zero,
                      leading: const Icon(Icons.circle, size: 10, color: FX.accent),
                      title: Text(titleCase(e['event_type'])),
                      subtitle: Text('${e['actor_name'] ?? 'System'} • ${fmtDate(e['created_at'], time: true)}'),
                    ))
                .toList(),
          ),
        ),

        const SectionTitle('Decision'),
        if (decided)
          FeatureCard(child: Text('This application was ${titleCase(status).toLowerCase()} on ${fmtDate(app['decided_at'])}.'))
        else
          Wrap(
            spacing: 10,
            runSpacing: 10,
            children: [
              FilledButton.icon(style: FilledButton.styleFrom(backgroundColor: FX.ok), onPressed: _approve, icon: const Icon(Icons.verified_rounded), label: const Text('Approve')),
              FilledButton.icon(style: FilledButton.styleFrom(backgroundColor: FX.button), onPressed: _approveWithConditions, icon: const Icon(Icons.rule_rounded), label: const Text('Approve with conditions')),
              OutlinedButton.icon(onPressed: _requestInfo, icon: const Icon(Icons.help_outline_rounded), label: const Text('Request more info')),
              OutlinedButton.icon(onPressed: _scheduleInspection, icon: const Icon(Icons.event_available_rounded), label: const Text('Schedule inspection')),
              FilledButton.icon(style: FilledButton.styleFrom(backgroundColor: FX.danger), onPressed: _reject, icon: const Icon(Icons.block_rounded), label: const Text('Reject')),
            ],
          ),
      ],
    );
  }
}

class _AiScoreCard extends StatelessWidget {
  final Map<String, dynamic> score;
  const _AiScoreCard({required this.score});

  @override
  Widget build(BuildContext context) {
    final value = asInt(score['score']) ?? 0;
    final color = value >= 80 ? FX.ok : (value >= 60 ? FX.accent : (value >= 40 ? FX.warn : FX.danger));
    final factors = Api().listOf(score['factors']);
    return FeatureCard(
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Row(children: [
          SizedBox(
            width: 64,
            height: 64,
            child: Stack(alignment: Alignment.center, children: [
              CircularProgressIndicator(value: value / 100, strokeWidth: 7, color: color, backgroundColor: FX.surface),
              Text('$value', style: GoogleFonts.dmSans(fontSize: 18, fontWeight: FontWeight.w800, color: color)),
            ]),
          ),
          const SizedBox(width: 14),
          Expanded(
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text('AI approval score', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800, fontSize: 15)),
              Text('Recommendation: ${titleCase(score['recommendation'])}', style: GoogleFonts.dmSans(color: color, fontWeight: FontWeight.w700)),
              Text('Advisory only — the decision stays with the admin.', style: GoogleFonts.dmSans(fontSize: 11.5, color: FX.muted)),
            ]),
          ),
        ]),
        const SizedBox(height: 10),
        ...factors.map((f) {
          final max = asDouble(f['max']) ?? 1;
          final pts = (asDouble(f['points']) ?? 0).clamp(0, max);
          return Padding(
            padding: const EdgeInsets.symmetric(vertical: 4),
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Row(children: [
                Expanded(child: Text(f['label']?.toString() ?? '', style: GoogleFonts.dmSans(fontSize: 12.5, fontWeight: FontWeight.w600))),
                Text('${pts.round()}/${max.round()}', style: GoogleFonts.dmSans(fontSize: 12)),
              ]),
              const SizedBox(height: 3),
              LinearProgressIndicator(value: pts / max, color: FX.accent, backgroundColor: FX.surface, minHeight: 5, borderRadius: BorderRadius.circular(4)),
              Text(f['detail']?.toString() ?? '', style: GoogleFonts.dmSans(fontSize: 11.5, color: FX.sub)),
            ]),
          );
        }),
      ]),
    );
  }
}

class _ConditionsDialog extends StatefulWidget {
  const _ConditionsDialog();

  @override
  State<_ConditionsDialog> createState() => _ConditionsDialogState();
}

class _ConditionsDialogState extends State<_ConditionsDialog> {
  final List<(String, DateTime)> _items = [];
  final _text = TextEditingController();
  DateTime _due = DateTime.now().add(const Duration(days: 30));

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: const Text('Approve with conditions'),
      content: SizedBox(
        width: 420,
        child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
          ..._items.map((c) => ListTile(
                dense: true,
                contentPadding: EdgeInsets.zero,
                leading: const Icon(Icons.rule_rounded, color: FX.accent),
                title: Text(c.$1),
                subtitle: Text('Due ${fmtDate(c.$2)}'),
                trailing: IconButton(icon: const Icon(Icons.delete_outline), onPressed: () => setState(() => _items.remove(c))),
              )),
          TextField(controller: _text, decoration: const InputDecoration(labelText: 'Condition (e.g. Install fire extinguishers)')),
          const SizedBox(height: 8),
          Row(children: [
            Expanded(child: Text('Due: ${fmtDate(_due)}')),
            TextButton(
              onPressed: () async {
                final d = await pickDateTime(context, initial: _due, withTime: false);
                if (d != null) setState(() => _due = d);
              },
              child: const Text('Change date'),
            ),
            IconButton.filled(
              style: IconButton.styleFrom(backgroundColor: FX.button),
              onPressed: () {
                if (_text.text.trim().isEmpty) return;
                setState(() {
                  _items.add((_text.text.trim(), _due));
                  _text.clear();
                });
              },
              icon: const Icon(Icons.add),
            ),
          ]),
        ]),
      ),
      actions: [
        TextButton(onPressed: () => Navigator.pop(context), child: const Text('Cancel')),
        FilledButton(
          style: FilledButton.styleFrom(backgroundColor: FX.button),
          onPressed: () {
            final items = [..._items];
            if (_text.text.trim().isNotEmpty) items.add((_text.text.trim(), _due));
            Navigator.pop(context, items);
          },
          child: const Text('Approve'),
        ),
      ],
    );
  }
}

class _InspectionDialog extends StatefulWidget {
  const _InspectionDialog();

  @override
  State<_InspectionDialog> createState() => _InspectionDialogState();
}

class _InspectionDialogState extends State<_InspectionDialog> {
  String _priority = 'standard';
  DateTime _when = DateTime.now().add(const Duration(days: 3));
  final Set<String> _scope = {'fire_safety', 'sanitation'};
  static const _areas = ['fire_safety', 'building_safety', 'sanitation', 'rooms', 'security', 'mess'];

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: const Text('Schedule field inspection'),
      content: SizedBox(
        width: 420,
        child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
          DropdownButtonFormField<String>(
            initialValue: _priority,
            decoration: const InputDecoration(labelText: 'Priority'),
            items: const [
              DropdownMenuItem(value: 'high', child: Text('High')),
              DropdownMenuItem(value: 'standard', child: Text('Standard')),
              DropdownMenuItem(value: 'low', child: Text('Low')),
            ],
            onChanged: (v) => setState(() => _priority = v ?? 'standard'),
          ),
          const SizedBox(height: 10),
          Row(children: [
            Expanded(child: Text('When: ${fmtDate(_when, time: true)}')),
            TextButton(
              onPressed: () async {
                final d = await pickDateTime(context, initial: _when);
                if (d != null) setState(() => _when = d);
              },
              child: const Text('Change'),
            ),
          ]),
          const SizedBox(height: 6),
          const Text('Scope'),
          Wrap(
            spacing: 6,
            children: _areas
                .map((a) => FilterChip(
                      label: Text(titleCase(a)),
                      selected: _scope.contains(a),
                      onSelected: (v) => setState(() => v ? _scope.add(a) : _scope.remove(a)),
                    ))
                .toList(),
          ),
        ]),
      ),
      actions: [
        TextButton(onPressed: () => Navigator.pop(context), child: const Text('Cancel')),
        FilledButton(
          style: FilledButton.styleFrom(backgroundColor: FX.button),
          onPressed: () => Navigator.pop(context, (_priority, _when, _scope.toList())),
          child: const Text('Schedule'),
        ),
      ],
    );
  }
}
