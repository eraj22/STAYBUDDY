import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';
import 'parent_child_switcher.dart';

/// P-2: notification preferences, weekly/monthly attendance pattern and
/// missed-curfew alerts.
class ParentAlertsScreen extends StatefulWidget {
  const ParentAlertsScreen({super.key});

  @override
  State<ParentAlertsScreen> createState() => _ParentAlertsScreenState();
}

class _ParentAlertsScreenState extends State<ParentAlertsScreen> with ParentChildState, SingleTickerProviderStateMixin {
  late final TabController _tabs = TabController(length: 2, vsync: this);
  final _patternKey = GlobalKey<AsyncViewState<Map<String, dynamic>>>();
  String _period = 'week';

  @override
  void initState() {
    super.initState();
    loadChildren();
  }

  @override
  void dispose() {
    _tabs.dispose();
    super.dispose();
  }

  @override
  void onChildChanged() => _patternKey.currentState?.reload();

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Alerts & attendance',
      bottom: TabBar(controller: _tabs, labelColor: FX.accent, indicatorColor: FX.accent, tabs: const [Tab(text: 'Attendance pattern'), Tab(text: 'Notification settings')]),
      body: TabBarView(controller: _tabs, children: [
        !childrenLoaded
            ? const Center(child: CircularProgressIndicator(color: FX.accent))
            : childId == null
                ? noChild()
                : Column(children: [
                    const SizedBox(height: 10),
                    childHeader(),
                    Expanded(child: _pattern()),
                  ]),
        const _PreferencesView(),
      ]),
    );
  }

  Widget _pattern() {
    return AsyncView<Map<String, dynamic>>(
      key: _patternKey,
      loader: () => Api().parentAttendancePattern(childId!, period: _period),
      builder: (context, data, reload) {
        final api = Api();
        final days = api.listOf(data['days']);
        final totals = api.mapOf(data['totals']);
        final alerts = api.listOf(data['missed_curfew_alerts']);
        return ListView(
          padding: const EdgeInsets.fromLTRB(16, 0, 16, 24),
          children: [
            SegmentedButton<String>(
              segments: const [ButtonSegment(value: 'week', label: Text('This week')), ButtonSegment(value: 'month', label: Text('Last 30 days'))],
              selected: {_period},
              onSelectionChanged: (v) {
                setState(() => _period = v.first);
                reload();
              },
            ),
            const SizedBox(height: 12),
            Row(children: [
              Expanded(child: StatTile(label: 'On-time days', value: '${totals['on_time_days'] ?? 0}', icon: Icons.verified_rounded, color: FX.ok)),
              const SizedBox(width: 8),
              Expanded(child: StatTile(label: 'Late returns', value: '${totals['late_returns'] ?? 0}', icon: Icons.schedule_rounded, color: FX.warn)),
            ]),
            Row(children: [
              Expanded(child: StatTile(label: 'Missed curfew', value: '${totals['missed_curfews'] ?? 0}', icon: Icons.nightlight_round, color: FX.danger)),
              const SizedBox(width: 8),
              Expanded(child: StatTile(label: 'Curfew time', value: '${data['curfew_time'] ?? '—'}', icon: Icons.lock_clock_rounded)),
            ]),
            const SectionTitle('Day by day'),
            FeatureCard(
              child: Wrap(
                spacing: 6,
                runSpacing: 6,
                children: days.map((d) {
                  final color = d['missed_curfew'] == true
                      ? FX.danger
                      : d['late_return'] == true
                          ? FX.warn
                          : (asInt(d['events']) ?? 0) > 0
                              ? FX.ok
                              : FX.border;
                  final date = DateTime.tryParse('${d['date']}');
                  return Tooltip(
                    message: '${fmtDate(d['date'])}: ${d['missed_curfew'] == true ? 'missed curfew' : d['late_return'] == true ? 'late return' : (asInt(d['events']) ?? 0) > 0 ? 'on time' : 'no gate records'}',
                    child: Container(
                      width: _period == 'week' ? 40 : 30,
                      height: _period == 'week' ? 52 : 36,
                      alignment: Alignment.center,
                      decoration: BoxDecoration(color: color.withValues(alpha: 0.85), borderRadius: BorderRadius.circular(8)),
                      child: Text(
                        _period == 'week' && date != null ? '${const ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][date.weekday - 1]}\n${date.day}' : '${date?.day ?? ''}',
                        textAlign: TextAlign.center,
                        style: GoogleFonts.dmSans(fontSize: 11, color: Colors.white, fontWeight: FontWeight.w700),
                      ),
                    ),
                  );
                }).toList(),
              ),
            ),
            Wrap(spacing: 12, children: [
              _legend(FX.ok, 'On time'),
              _legend(FX.warn, 'Late return'),
              _legend(FX.danger, 'Missed curfew'),
              _legend(FX.border, 'No records'),
            ]),
            SectionTitle('Missed-curfew alerts (${alerts.length})'),
            if (alerts.isEmpty) const FeatureCard(child: Text('No curfew issues in this period. 🎉')),
            ...alerts.map((a) => FeatureCard(
                  padding: const EdgeInsets.all(12),
                  child: Row(children: [
                    Icon(Icons.warning_amber_rounded, color: FX.danger),
                    const SizedBox(width: 10),
                    Expanded(child: Text('${titleCase(a['exception_type'])} on ${fmtDate(a['policy_date'])}\n${a['hostel_name'] ?? ''}')),
                    StatusChip(a['status']?.toString() ?? 'open'),
                  ]),
                )),
          ],
        );
      },
    );
  }

  Widget _legend(Color c, String label) => Row(mainAxisSize: MainAxisSize.min, children: [
        Container(width: 12, height: 12, decoration: BoxDecoration(color: c, borderRadius: BorderRadius.circular(3))),
        const SizedBox(width: 4),
        Text(label, style: GoogleFonts.dmSans(fontSize: 12)),
      ]);
}

class _PreferencesView extends StatefulWidget {
  const _PreferencesView();

  @override
  State<_PreferencesView> createState() => _PreferencesViewState();
}

class _PreferencesViewState extends State<_PreferencesView> {
  static const _items = [
    ('attendance_updates', 'Attendance & curfew', 'Entry/exit, late returns and missed curfew', Icons.fact_check_outlined),
    ('fee_reminders', 'Fee reminders', 'Upcoming and overdue rent', Icons.receipt_long_outlined),
    ('announcements', 'Hostel announcements', 'Notices from the warden', Icons.campaign_outlined),
    ('complaint_updates', 'Complaint updates', 'Progress on your child\'s complaints', Icons.report_outlined),
    ('location_updates', 'Location & safe zones', 'Geofence entry/exit events', Icons.location_on_outlined),
    ('transport_updates', 'Transport', 'Pick-up, drop-off and delays', Icons.directions_bus_outlined),
    ('communication_updates', 'Messages & meetings', 'Chat messages and meeting responses', Icons.forum_outlined),
    ('booking_updates', 'Booking updates', 'Booking approvals and changes', Icons.event_note_outlined),
  ];
  Map<String, dynamic>? _prefs;
  String? _error;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final p = await Api().notificationPreferences();
      if (mounted) setState(() => _prefs = p);
    } catch (e) {
      if (mounted) setState(() => _error = errorText(e));
    }
  }

  Future<void> _toggle(String key, bool value) async {
    final previous = _prefs?[key];
    setState(() => _prefs = {...?_prefs, key: value});
    try {
      await Api().saveNotificationPreferences({key: value});
    } catch (e) {
      if (!mounted) return;
      setState(() => _prefs = {...?_prefs, key: previous});
      showSnack(context, errorText(e), error: true);
    }
  }

  @override
  Widget build(BuildContext context) {
    if (_error != null) return EmptyState(icon: Icons.cloud_off_rounded, title: 'Could not load settings', message: _error);
    if (_prefs == null) return const Center(child: CircularProgressIndicator(color: FX.accent));
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        FeatureCard(
          color: FX.dangerTint,
          child: Row(children: [
            Icon(Icons.emergency_rounded, color: FX.danger),
            const SizedBox(width: 10),
            const Expanded(child: Text('Emergency alerts are always delivered and cannot be turned off.')),
          ]),
        ),
        ..._items.map((i) => FeatureCard(
              padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
              child: SwitchListTile(
                value: _prefs![i.$1] != false,
                activeThumbColor: FX.accent,
                secondary: Icon(i.$4, color: FX.accent),
                title: Text(i.$2, style: GoogleFonts.dmSans(fontWeight: FontWeight.w700)),
                subtitle: Text(i.$3),
                onChanged: (v) => _toggle(i.$1, v),
              ),
            )),
      ],
    );
  }
}
