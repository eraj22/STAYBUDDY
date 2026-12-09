import 'package:flutter/material.dart';
import '../../utils/validators.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../api.dart';
import '../../widgets/feature_ui.dart';
import '../../widgets/cnic_upload.dart';

const _relations = ['father', 'mother', 'guardian', 'brother', 'sister', 'uncle', 'aunt', 'grandparent', 'other'];

/// A student's guardians (father, mother, other...). Used by the student
/// ("My guardians") and by wardens/owners for one of their residents.
class GuardiansScreen extends StatefulWidget {
  /// null = the signed-in student; otherwise a resident managed by staff.
  final int? studentId;
  final String? studentName;
  const GuardiansScreen({super.key, this.studentId, this.studentName});

  @override
  State<GuardiansScreen> createState() => _GuardiansScreenState();
}

class _GuardiansScreenState extends State<GuardiansScreen> {
  final _api = Api();
  final _key = GlobalKey<AsyncViewState<List<Map<String, dynamic>>>>();
  bool get _staff => widget.studentId != null;
  String get _base => _staff ? '/api/staff/students/${widget.studentId}/guardians' : '/api/student/guardians';

  Future<List<Map<String, dynamic>>> _load() async => _api.listOf(await _api.getJson(_base), 'guardians');

  String _or(dynamic v) => (v ?? '').toString().trim().isEmpty ? 'Not provided' : v.toString();

  Future<void> _add() async {
    final name = TextEditingController(), email = TextEditingController(), phone = TextEditingController(), cnic = TextEditingController(), city = TextEditingController();
    final otherRelation = TextEditingController();
    String relation = 'mother';
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setLocal) => AlertDialog(
          title: const Text('Add a guardian'),
          // 17.x: a narrower, centred box; Cancel bottom-left, Add bottom-right.
          actionsAlignment: MainAxisAlignment.spaceBetween,
          content: SizedBox(
            width: 420,
            child: SingleChildScrollView(
            child: Column(mainAxisSize: MainAxisSize.min, children: [
              Text(
                'If this person already has a StayBuddy guardian account (for example for a brother or sister), use the same email and they will be linked to this resident too.',
                style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub),
              ),
              const SizedBox(height: 10),
              DropdownButtonFormField<String>(
                initialValue: relation,
                dropdownColor: FX.sheet,
                decoration: const InputDecoration(labelText: 'Relation'),
                // Light text in the dark list; dark text once chosen (white field).
                items: _relations.map((r) => DropdownMenuItem(value: r, child: Text(titleCase(r), style: const TextStyle(color: Colors.white)))).toList(),
                selectedItemBuilder: (_) => _relations.map((r) => Align(alignment: Alignment.centerLeft, child: Text(titleCase(r), style: const TextStyle(color: Color(0xFF0B3B3A))))).toList(),
                onChanged: (v) => setLocal(() => relation = v ?? relation),
              ),
              // Round 18: "Other" asks for the relation in words.
              if (relation == 'other') ...[
                const SizedBox(height: 10),
                TextField(
                  controller: otherRelation,
                  inputFormatters: [FilteringTextInputFormatter.allow(RegExp(r'[A-Za-z ]')), LengthLimitingTextInputFormatter(40)],
                  decoration: const InputDecoration(labelText: 'Relation with the resident *', hintText: 'e.g. Cousin'),
                ),
              ],
              const SizedBox(height: 10),
              TextField(controller: name, decoration: const InputDecoration(labelText: 'Full name *')),
              const SizedBox(height: 10),
              TextField(controller: email, keyboardType: TextInputType.emailAddress, decoration: const InputDecoration(labelText: 'Email *')),
              const SizedBox(height: 10),
              TextField(controller: phone, keyboardType: TextInputType.phone, inputFormatters: Validators.phoneFormatters, decoration: const InputDecoration(labelText: 'Phone', hintText: '03XXXXXXXXX')),
              const SizedBox(height: 10),
              TextField(controller: cnic, keyboardType: TextInputType.number, inputFormatters: Validators.cnicFormatters, decoration: const InputDecoration(labelText: 'CNIC *', hintText: '13 digits')),
              const SizedBox(height: 10),
              // Round 19: the guardian's city is asked for too.
              TextField(
                controller: city,
                inputFormatters: [FilteringTextInputFormatter.allow(RegExp(r'[A-Za-z .-]')), LengthLimitingTextInputFormatter(80)],
                decoration: const InputDecoration(labelText: 'City *', hintText: 'e.g. Karachi'),
              ),
            ]),
          ),
          ),
          actions: [
            TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Cancel')),
            FilledButton(onPressed: () => Navigator.pop(ctx, true), child: const Text('Add guardian')),
          ],
        ),
      ),
    );
    if (ok != true || !mounted) return;
    if (name.text.trim().isEmpty || email.text.trim().isEmpty) {
      showSnack(context, 'Name and email are required.', error: true);
      return;
    }
    final relationText = relation == 'other' ? otherRelation.text.trim().replaceAll(RegExp(r'\s+'), ' ') : relation;
    if (!RegExp(r'^[A-Za-z][A-Za-z ]{1,39}$').hasMatch(relationText) || relationText.toLowerCase() == 'other') {
      showSnack(context, 'Enter the relation with the resident in words (letters only).', error: true);
      return;
    }
    if (cnic.text.replaceAll(RegExp(r'\D'), '').length != 13) {
      showSnack(context, 'Guardian CNIC must be exactly 13 digits.', error: true);
      return;
    }
    if (city.text.trim().length < 2) {
      showSnack(context, "Enter the guardian's city.", error: true);
      return;
    }
    try {
      final result = _api.mapOf(await _api.postJson(_base, {
        'name': name.text.trim(),
        'email': email.text.trim(),
        'phone': phone.text.trim(),
        'cnic': cnic.text.trim(),
        'city': city.text.trim(),
        'relation': relationText.toLowerCase(),
      }));
      if (!mounted) return;
      _key.currentState?.reload();
      final password = result['temporary_password']?.toString();
      if (password != null) {
        final login = result['login_email']?.toString() ?? email.text.trim();
        await showDialog(
          context: context,
          builder: (ctx) => AlertDialog(
            title: const Text('Guardian account created'),
            content: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
              const Text('Share these sign-in details with the guardian. They can sign in from the Guardian option.'),
              const SizedBox(height: 12),
              SelectableText('Login: $login\nTemporary password: $password', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700, color: Colors.white)),
            ]),
            actions: [
              TextButton(
                onPressed: () => Clipboard.setData(ClipboardData(text: 'StayBuddy guardian login\nEmail: $login\nPassword: $password')),
                child: const Text('Copy'),
              ),
              FilledButton(onPressed: () => Navigator.pop(ctx), child: const Text('Done')),
            ],
          ),
        );
      } else {
        showSnack(context, result['message']?.toString() ?? 'Guardian linked');
      }
    } catch (e) {
      if (mounted) showSnack(context, errorText(e), error: true);
    }
  }

  Future<void> _remove(Map<String, dynamic> g) async {
    final yes = await confirmDialog(context, title: 'Remove ${g['name']}?', message: 'They will no longer see this student in their StayBuddy account.', confirm: 'Remove', destructive: true);
    if (!yes || !mounted) return;
    final ok = await runAction(context, () => _api.deleteJson('$_base/${g['parent_user_id']}'), success: 'Guardian removed');
    if (ok) _key.currentState?.reload();
  }

  Future<void> _makePrimary(Map<String, dynamic> g) async {
    final ok = await runAction(context, () => _api.patchJson('/api/student/guardians/${g['parent_user_id']}', {'is_primary': true}), success: '${g['name']} is now the primary guardian');
    if (ok) _key.currentState?.reload();
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: _staff ? 'Guardians of ${widget.studentName ?? 'student'}' : 'My guardians',
      body: AsyncView<List<Map<String, dynamic>>>(
        key: _key,
        loader: _load,
        builder: (context, guardians, reload) => ListView(
          padding: const EdgeInsets.fromLTRB(16, 4, 16, 30),
          children: [
            FeatureCard(
              color: FX.cardAlt,
              child: Row(children: [
                const Icon(Icons.family_restroom_rounded, color: FX.accent),
                const SizedBox(width: 12),
                Expanded(
                  child: Text(
                    'A resident can have several guardians — father, mother or anyone responsible for them. '
                    'Each guardian gets their own login, and one guardian can follow several residents, even in different hostels.',
                    style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub, height: 1.4),
                  ),
                ),
              ]),
            ),
            SectionTitle('Guardians (${guardians.length})', trailing: FilledButton.icon(onPressed: _add, icon: const Icon(Icons.person_add_alt_1_rounded, size: 18), label: const Text('Add'))),
            if (guardians.isEmpty) const EmptyState(icon: Icons.family_restroom_rounded, title: 'No guardians linked yet', message: 'Add a guardian so they can follow attendance, rent and emergencies.'),
            ...guardians.map((g) => FeatureCard(
                  child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    Row(children: [
                      CircleAvatar(
                        backgroundColor: const Color(0x1F4ED2AA),
                        child: Text('${g['name']}'.isEmpty ? '?' : '${g['name']}'.substring(0, 1).toUpperCase(), style: GoogleFonts.dmSans(color: FX.accent, fontWeight: FontWeight.w800)),
                      ),
                      const SizedBox(width: 12),
                      Expanded(
                        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                          Text('${g['name']}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800, fontSize: 16, color: Colors.white)),
                          Text(
                            [
                              titleCase(g['relation'] ?? 'guardian'),
                              if ((asInt(g['linked_students']) ?? 1) > 1) 'follows ${g['linked_students']} students',
                            ].join(' • '),
                            style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub),
                          ),
                        ]),
                      ),
                      if (g['is_primary'] == true) const StatusChip('Primary', color: FX.ok),
                    ]),
                    const SizedBox(height: 8),
                    KeyValueRow('Relation', titleCase(g['relation'] ?? 'guardian')),
                    // Round 19: complete guardian details.
                    KeyValueRow('Phone', _or(g['phone'])),
                    KeyValueRow('Email', _or(g['personal_email'] ?? g['login_email'])),
                    KeyValueRow('CNIC', _or(g['cnic'])),
                    KeyValueRow('City', _or(g['city'])),
                    KeyValueRow('Login', '${g['login_email'] ?? '—'}'),
                    KeyValueRow('Residents followed', '${asInt(g['linked_students']) ?? 1}'),
                    Wrap(spacing: 4, children: [
                      // Round 18: no Call button here.
                      if (!_staff && g['is_primary'] != true)
                        TextButton.icon(onPressed: () => _makePrimary(g), icon: const Icon(Icons.star_outline_rounded, size: 18), label: const Text('Make primary')),
                      TextButton.icon(
                        onPressed: () => _remove(g),
                        style: TextButton.styleFrom(foregroundColor: FX.danger),
                        icon: const Icon(Icons.link_off_rounded, size: 18),
                        label: const Text('Remove'),
                      ),
                    ]),
                  ]),
                )),
            // 16.x: owners and wardens see the CNIC pictures the student and
            // their parents uploaded from their own portals.
            if (_staff) ...[
              const SectionTitle('CNIC pictures'),
              FeatureCard(child: StaffCnicDocumentsPanel(studentId: widget.studentId!)),
            ],
          ],
        ),
      ),
    );
  }
}

/// Wardens / owners: pick a resident, then manage their guardians.
class StaffGuardiansScreen extends StatefulWidget {
  const StaffGuardiansScreen({super.key});

  @override
  State<StaffGuardiansScreen> createState() => _StaffGuardiansScreenState();
}

// Round 18: search by the student's name and filter by floor / room.
class _StaffGuardiansScreenState extends State<StaffGuardiansScreen> {
  final _api = Api();
  final _search = TextEditingController();
  String? _floor;
  String? _room;

  @override
  void dispose() {
    _search.dispose();
    super.dispose();
  }

  String _floorOf(Map<String, dynamic> r) => (r['floor_label'] ?? '').toString().trim().isEmpty ? 'No floor' : r['floor_label'].toString();
  String _roomOf(Map<String, dynamic> r) => (r['room_number'] ?? '').toString().trim().isEmpty ? 'No room' : r['room_number'].toString();

  Widget _dropdown(String hint, String? value, List<String> options, ValueChanged<String?> onChanged) => DropdownButtonFormField<String?>(
        initialValue: value,
        isExpanded: true,
        dropdownColor: FX.sheet,
        decoration: InputDecoration(labelText: hint),
        items: [
          DropdownMenuItem<String?>(value: null, child: Text('All', style: GoogleFonts.dmSans(color: Colors.white))),
          ...options.map((o) => DropdownMenuItem<String?>(value: o, child: Text(o, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: Colors.white)))),
        ],
        selectedItemBuilder: (_) => [
          Align(alignment: Alignment.centerLeft, child: Text('All', style: GoogleFonts.dmSans(color: Colors.white))),
          ...options.map((o) => Align(alignment: Alignment.centerLeft, child: Text(o, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: Colors.white)))),
        ],
        onChanged: onChanged,
      );

  @override
  Widget build(BuildContext context) {
    final api = _api;
    return FeatureScaffold(
      title: 'Residents & guardians',
      body: AsyncView<List<Map<String, dynamic>>>(
        loader: () async => api.listOf(await api.getJson('/api/staff/residents'), 'residents'),
        builder: (context, residents, reload) {
          if (residents.isEmpty) return ListView(children: const [EmptyState(icon: Icons.groups_rounded, title: 'No residents yet')]);
          final floors = residents.map(_floorOf).toSet().toList()..sort();
          final rooms = residents.where((r) => _floor == null || _floorOf(r) == _floor).map(_roomOf).toSet().toList()..sort();
          final query = _search.text.trim().toLowerCase();
          final shown = residents.where((r) =>
              (_floor == null || _floorOf(r) == _floor) &&
              (_room == null || _roomOf(r) == _room) &&
              (query.isEmpty || '${r['name']}'.toLowerCase().contains(query))).toList();
          return ListView(
            padding: const EdgeInsets.fromLTRB(16, 4, 16, 30),
            children: [
              TextField(
                controller: _search,
                onChanged: (_) => setState(() {}),
                decoration: const InputDecoration(prefixIcon: Icon(Icons.search_rounded), hintText: 'Search by resident name'),
              ),
              const SizedBox(height: 10),
              Row(children: [
                Expanded(child: _dropdown('Floor', _floor, floors, (v) => setState(() { _floor = v; _room = null; }))),
                const SizedBox(width: 10),
                Expanded(child: _dropdown('Room', rooms.contains(_room) ? _room : null, rooms, (v) => setState(() => _room = v))),
              ]),
              const SizedBox(height: 12),
              if (shown.isEmpty) const EmptyState(icon: Icons.search_off_rounded, title: 'No residents match', message: 'Change the search or the floor / room filter.'),
              ...shown.map((r) => FeatureCard(
                      onTap: () async {
                        await Navigator.push(context, MaterialPageRoute(builder: (_) => GuardiansScreen(studentId: asInt(r['id']), studentName: '${r['name']}')));
                        reload();
                      },
                      child: Row(children: [
                        const CircleAvatar(backgroundColor: Color(0x1F4ED2AA), child: Icon(Icons.person_rounded, color: FX.accent)),
                        const SizedBox(width: 12),
                        Expanded(
                          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                            Text('${r['name']}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800, color: Colors.white)),
                            Text([
                              '${r['hostel_name'] ?? ''}',
                              if ((r['floor_label'] ?? '').toString().isNotEmpty) '${r['floor_label']}',
                              if (r['room_number'] != null) 'Room ${r['room_number']}',
                              if ((r['bed_number'] ?? '').toString().isNotEmpty) 'Bed ${r['bed_number']}',
                            ].where((p) => p.isNotEmpty).join(' • '), style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
                          ]),
                        ),
                        StatusChip('${r['guardian_count']} guardian${r['guardian_count'] == 1 ? '' : 's'}', color: (asInt(r['guardian_count']) ?? 0) == 0 ? FX.warn : FX.ok),
                        const SizedBox(width: 6),
                        const Icon(Icons.chevron_right_rounded, color: FX.sub),
                      ]),
                    )),
            ],
          );
        },
      ),
    );
  }
}
