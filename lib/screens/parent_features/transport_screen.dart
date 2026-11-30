import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:url_launcher/url_launcher.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';
import 'parent_child_switcher.dart';

/// P-8: transport assignment, stops, driver and recent trip events.
/// Used by parents (for the selected child) and by students (their own).
class TransportScreen extends StatefulWidget {
  final bool parentView;
  const TransportScreen({super.key, this.parentView = true});

  @override
  State<TransportScreen> createState() => _TransportScreenState();
}

class _TransportScreenState extends State<TransportScreen> with ParentChildState {
  final _key = GlobalKey<AsyncViewState<List<Map<String, dynamic>>>>();

  @override
  void initState() {
    super.initState();
    if (widget.parentView) loadChildren();
  }

  @override
  void onChildChanged() => _key.currentState?.reload();

  Widget _list() {
    return AsyncView<List<Map<String, dynamic>>>(
      key: _key,
      loader: () => widget.parentView ? Api().parentTransport(childId!) : Api().studentTransport(),
      builder: (context, items, reload) {
        if (items.isEmpty) {
          return ListView(children: const [EmptyState(icon: Icons.directions_bus_rounded, title: 'No transport assigned', message: 'Ask the hostel warden to add you to a shuttle or bus service.')]);
        }
        return ListView(
          padding: const EdgeInsets.all(16),
          children: items.map((a) {
            final events = Api().listOf(a['recent_events']);
            return FeatureCard(
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Row(children: [
                  const Icon(Icons.directions_bus_rounded, color: FX.accent, size: 28),
                  const SizedBox(width: 10),
                  Expanded(child: Text('${a['service_name']}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800, fontSize: 16))),
                  StatusChip('${a['mode']}', color: FX.accent),
                ]),
                const SizedBox(height: 8),
                KeyValueRow('Pick-up', a['pickup_stop'] == null ? '—' : '${a['pickup_stop']}${a['pickup_time'] != null ? ' at ${'${a['pickup_time']}'.substring(0, 5)}' : ''}'),
                KeyValueRow('Drop-off', a['dropoff_stop'] == null ? '—' : '${a['dropoff_stop']}${a['dropoff_time'] != null ? ' at ${'${a['dropoff_time']}'.substring(0, 5)}' : ''}'),
                KeyValueRow('Days', a['operating_days'] is List ? (a['operating_days'] as List).join(', ') : '—'),
                KeyValueRow('Vehicle', '${a['vehicle_number'] ?? '—'}'),
                KeyValueRow('Driver', '${a['driver_name'] ?? '—'}'),
                if (a['monthly_cost'] != null) KeyValueRow('Monthly cost', 'PKR ${a['monthly_cost']}'),
                if (a['safety_features'] is List && (a['safety_features'] as List).isNotEmpty)
                  Wrap(spacing: 6, children: (a['safety_features'] as List).map((s) => Chip(avatar: const Icon(Icons.verified_user_outlined, size: 16), label: Text('$s'))).toList()),
                if (a['driver_phone'] != null)
                  TextButton.icon(onPressed: () => launchUrl(Uri.parse('tel:${a['driver_phone']}')), icon: const Icon(Icons.call_rounded), label: const Text('Call driver')),
                const Divider(),
                Text('Recent trips', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700)),
                if (events.isEmpty) const Text('No trip updates yet.'),
                ...events.take(8).map((e) => ListTile(
                      dense: true,
                      contentPadding: EdgeInsets.zero,
                      leading: Icon(e['event_type'] == 'delayed' || e['event_type'] == 'cancelled' ? Icons.warning_amber_rounded : Icons.route_rounded,
                          color: e['event_type'] == 'delayed' || e['event_type'] == 'cancelled' ? FX.warn : FX.accent),
                      title: Text(titleCase(e['event_type'])),
                      subtitle: Text('${fmtDate(e['occurred_at'], time: true)}${e['note'] != null ? ' • ${e['note']}' : ''}'),
                    )),
              ]),
            );
          }).toList(),
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Transport',
      body: !widget.parentView
          ? _list()
          : !childrenLoaded
              ? const Center(child: CircularProgressIndicator(color: FX.accent))
              : childId == null
                  ? noChild()
                  : Column(children: [childHeader(), Expanded(child: _list())]),
    );
  }
}
