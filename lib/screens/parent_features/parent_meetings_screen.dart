import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:url_launcher/url_launcher.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';
import 'parent_child_switcher.dart';

/// P-4: call the warden and schedule / track meetings with hostel staff.
class ParentMeetingsScreen extends StatefulWidget {
  const ParentMeetingsScreen({super.key});

  @override
  State<ParentMeetingsScreen> createState() => _ParentMeetingsScreenState();
}

class _ParentMeetingsScreenState extends State<ParentMeetingsScreen> with ParentChildState {
  final _key = GlobalKey<AsyncViewState<(Map<String, dynamic>, List<Map<String, dynamic>>)>>();

  @override
  void initState() {
    super.initState();
    loadChildren();
  }

  @override
  void onChildChanged() => _key.currentState?.reload();

  Future<(Map<String, dynamic>, List<Map<String, dynamic>>)> _load() async {
    final results = await Future.wait([Api().parentChildHostel(childId!), Api().parentMeetings()]);
    return (results[0] as Map<String, dynamic>, results[1] as List<Map<String, dynamic>>);
  }

  Future<void> _schedule(Map<String, dynamic> info) async {
    final hostelId = asInt(Api().mapOf(info['hostel'])['id']);
    if (hostelId == null) {
      showSnack(context, 'Your child needs an active hostel stay to request a meeting.', error: true);
      return;
    }
    final staff = [...Api().listOf(info['wardens']).map((w) => {...w, 'role': 'Warden'}), ...Api().listOf(info['owners']).map((o) => {...o, 'role': 'Owner'})];
    final topic = TextEditingController(), details = TextEditingController();
    int? staffId = staff.isEmpty ? null : asInt(staff.first['id']);
    String mode = 'in_person';
    int duration = 30;
    DateTime when = DateTime.now().add(const Duration(days: 2));
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setLocal) => AlertDialog(
          title: const Text('Request a meeting'),
          content: SingleChildScrollView(
            child: Column(mainAxisSize: MainAxisSize.min, children: [
              TextField(controller: topic, decoration: const InputDecoration(labelText: 'Topic *', hintText: 'e.g. Discuss room change')),
              TextField(controller: details, maxLines: 2, decoration: const InputDecoration(labelText: 'Details')),
              if (staff.isNotEmpty)
                DropdownButtonFormField<int?>(
                  initialValue: staffId,
                  decoration: const InputDecoration(labelText: 'Meet with'),
                  items: [
                    const DropdownMenuItem<int?>(value: null, child: Text('Any staff member')),
                    ...staff.map((s) => DropdownMenuItem<int?>(value: asInt(s['id']), child: Text('${s['role']} ${s['name']}'))),
                  ],
                  onChanged: (v) => setLocal(() => staffId = v),
                ),
              DropdownButtonFormField<String>(
                initialValue: mode,
                decoration: const InputDecoration(labelText: 'Mode'),
                items: const [DropdownMenuItem(value: 'in_person', child: Text('In person')), DropdownMenuItem(value: 'voice', child: Text('Voice call'))],
                onChanged: (v) => setLocal(() => mode = v ?? mode),
              ),
              DropdownButtonFormField<int>(
                initialValue: duration,
                decoration: const InputDecoration(labelText: 'Duration'),
                items: const [15, 30, 45, 60].map((d) => DropdownMenuItem(value: d, child: Text('$d minutes'))).toList(),
                onChanged: (v) => setLocal(() => duration = v ?? duration),
              ),
              Row(children: [
                Expanded(child: Text('When: ${fmtDate(when, time: true)}')),
                TextButton(
                  onPressed: () async {
                    final d = await pickDateTime(ctx, initial: when);
                    if (d != null) setLocal(() => when = d);
                  },
                  child: const Text('Change'),
                ),
              ]),
            ]),
          ),
          actions: [
            TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Cancel')),
            FilledButton(style: FilledButton.styleFrom(backgroundColor: FX.button), onPressed: () => Navigator.pop(ctx, true), child: const Text('Send request')),
          ],
        ),
      ),
    );
    if (ok != true || topic.text.trim().isEmpty || !mounted) return;
    final done = await runAction(
      context,
      () => Api().requestParentMeeting(childId!, hostelId: hostelId, staffId: staffId, scheduledFor: when, durationMinutes: duration, mode: mode, topic: topic.text.trim(), details: details.text.trim()),
      success: 'Meeting requested. You will be notified when staff respond.',
    );
    if (done) _key.currentState?.reload();
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Warden & meetings',
      body: !childrenLoaded
          ? const Center(child: CircularProgressIndicator(color: FX.accent))
          : childId == null
              ? noChild()
              : Column(children: [
                  childHeader(),
                  Expanded(
                    child: AsyncView<(Map<String, dynamic>, List<Map<String, dynamic>>)>(
                      key: _key,
                      loader: _load,
                      builder: (context, data, reload) {
                        final (info, meetings) = data;
                        final api = Api();
                        final wardens = api.listOf(info['wardens']);
                        final student = api.mapOf(info['student']);
                        final mine = meetings.where((m) => asInt(m['student_user_id']) == childId).toList();
                        return ListView(
                          padding: const EdgeInsets.fromLTRB(16, 0, 16, 24),
                          children: [
                            const SectionTitle('Call'),
                            if (wardens.isEmpty) const FeatureCard(child: Text('No warden is assigned to your child\'s hostel yet.')),
                            ...wardens.map((w) => FeatureCard(
                                  padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
                                  child: ListTile(
                                    contentPadding: EdgeInsets.zero,
                                    leading: const CircleAvatar(backgroundColor: FX.surface, child: Icon(Icons.badge_rounded, color: FX.accent)),
                                    title: Text('Warden ${w['name']}'),
                                    subtitle: Text('${w['phone'] ?? 'No phone on file'}'),
                                    trailing: w['phone'] == null
                                        ? null
                                        : FilledButton.icon(
                                            style: FilledButton.styleFrom(backgroundColor: FX.ok),
                                            onPressed: () => launchUrl(Uri.parse('tel:${w['phone']}')),
                                            icon: const Icon(Icons.call_rounded, size: 18),
                                            label: const Text('Call'),
                                          ),
                                  ),
                                )),
                            if (student['phone'] != null)
                              FeatureCard(
                                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
                                child: ListTile(
                                  contentPadding: EdgeInsets.zero,
                                  leading: const CircleAvatar(backgroundColor: FX.surface, child: Icon(Icons.person_rounded, color: FX.accent)),
                                  title: Text('${student['name']}'),
                                  subtitle: Text('${student['phone']}'),
                                  trailing: IconButton(onPressed: () => launchUrl(Uri.parse('tel:${student['phone']}')), icon: const Icon(Icons.call_rounded, color: FX.ok)),
                                ),
                              ),
                            SectionTitle('Meetings (${mine.length})',
                                trailing: FilledButton.tonalIcon(onPressed: () => _schedule(info), icon: const Icon(Icons.event_available_rounded, size: 18), label: const Text('Schedule'))),
                            if (mine.isEmpty) const FeatureCard(child: Text('No meeting requests yet.')),
                            ...mine.map((m) {
                              final status = m['status']?.toString() ?? 'pending';
                              return FeatureCard(
                                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                                  Row(children: [
                                    Expanded(child: Text('${m['topic']}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800))),
                                    StatusChip(status),
                                  ]),
                                  Text('${fmtDate(m['scheduled_for'], time: true)} • ${m['duration_minutes']} min • ${m['mode'] == 'voice' ? 'Voice call' : 'In person'}'),
                                  if (m['requested_staff_name'] != null) Text('With ${m['requested_staff_name']}', style: GoogleFonts.dmSans(color: FX.sub)),
                                  if ((m['response_note'] ?? '').toString().isNotEmpty) Text('Staff: ${m['response_note']}', style: GoogleFonts.dmSans(color: FX.accent)),
                                  if (['pending', 'accepted', 'rescheduled'].contains(status))
                                    Align(
                                      alignment: Alignment.centerRight,
                                      child: TextButton(
                                        onPressed: () async {
                                          final ok = await runAction(context, () => Api().cancelParentMeeting(asInt(m['id'])!), success: 'Meeting cancelled');
                                          if (ok) reload();
                                        },
                                        style: TextButton.styleFrom(foregroundColor: FX.danger),
                                        child: const Text('Cancel request'),
                                      ),
                                    ),
                                ]),
                              );
                            }),
                          ],
                        );
                      },
                    ),
                  ),
                ]),
    );
  }
}
