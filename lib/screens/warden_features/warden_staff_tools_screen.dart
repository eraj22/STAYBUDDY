import 'package:flutter/material.dart';
import '../../utils/validators.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';

/// P-4 (staff side): approve, decline, reschedule or complete parent meeting requests.
class StaffMeetingRequestsScreen extends StatefulWidget {
  const StaffMeetingRequestsScreen({super.key});

  @override
  State<StaffMeetingRequestsScreen> createState() => _StaffMeetingRequestsScreenState();
}

class _StaffMeetingRequestsScreenState extends State<StaffMeetingRequestsScreen> {
  final _key = GlobalKey<AsyncViewState<List<Map<String, dynamic>>>>();

  Future<void> _respond(Map<String, dynamic> m, String status) async {
    DateTime? when;
    if (status == 'rescheduled') {
      when = await pickDateTime(context, initial: DateTime.now().add(const Duration(days: 2)));
      if (when == null) return;
    }
    if (!mounted) return;
    final note = await promptText(
      context,
      title: switch (status) { 'accepted' => 'Accept meeting', 'declined' => 'Decline meeting', 'completed' => 'Mark completed', _ => 'Reschedule meeting' },
      hint: 'Note for the guardian (optional)',
      required: status == 'declined',
      confirm: 'Send',
    );
    if (note == null || !mounted) return;
    final ok = await runAction(
      context,
      () => Api().patchJson('/api/staff/meeting-requests/${m['id']}', {
        'status': status,
        'response_note': note,
        if (when != null) 'scheduled_for': when.toUtc().toIso8601String(),
      }),
      success: 'Guardian notified',
    );
    if (ok) _key.currentState?.reload();
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Guardian meeting requests',
      body: AsyncView<List<Map<String, dynamic>>>(
        key: _key,
        loader: () async => Api().listOf(await Api().getJson('/api/staff/meeting-requests'), 'meetings'),
        builder: (context, meetings, reload) {
          if (meetings.isEmpty) {
            return ListView(children: const [EmptyState(icon: Icons.event_available_rounded, title: 'No meeting requests', message: 'Requests from guardians appear here.')]);
          }
          return ListView(
            padding: const EdgeInsets.all(16),
            children: meetings.map((m) {
              final status = m['status']?.toString() ?? 'pending';
              final open = ['pending', 'accepted', 'rescheduled'].contains(status);
              return FeatureCard(
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Row(children: [
                    Expanded(child: Text('${m['topic']}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800, fontSize: 16))),
                    StatusChip(status),
                  ]),
                  const SizedBox(height: 4),
                  Text('${m['parent_name']} (parent of ${m['student_name']})', style: GoogleFonts.dmSans(color: FX.sub)),
                  Text('${fmtDate(m['scheduled_for'], time: true)} • ${m['duration_minutes']} min • ${m['mode'] == 'voice' ? 'Voice call' : 'In person'}',
                      style: GoogleFonts.dmSans(fontSize: 13)),
                  if ((m['details'] ?? '').toString().isNotEmpty) Padding(padding: const EdgeInsets.only(top: 6), child: Text('${m['details']}')),
                  if ((m['response_note'] ?? '').toString().isNotEmpty)
                    Text('Your note: ${m['response_note']}', style: GoogleFonts.dmSans(fontSize: 12, color: FX.accent)),
                  if (open)
                    Wrap(spacing: 6, children: [
                      if (status == 'pending') TextButton(onPressed: () => _respond(m, 'accepted'), child: const Text('Accept')),
                      TextButton(onPressed: () => _respond(m, 'rescheduled'), child: const Text('Reschedule')),
                      if (status != 'pending') TextButton(onPressed: () => _respond(m, 'completed'), child: const Text('Mark completed')),
                      TextButton(onPressed: () => _respond(m, 'declined'), style: TextButton.styleFrom(foregroundColor: FX.danger), child: const Text('Decline')),
                    ]),
                ]),
              );
            }).toList(),
          );
        },
      ),
    );
  }
}

/// P-8 (staff side): create transport services, add stops, assign residents
/// and post trip updates that notify parents.
class StaffTransportScreen extends StatefulWidget {
  const StaffTransportScreen({super.key});

  @override
  State<StaffTransportScreen> createState() => _StaffTransportScreenState();
}

class _StaffTransportScreenState extends State<StaffTransportScreen> {
  final _key = GlobalKey<AsyncViewState<Map<String, dynamic>>>();
  final _api = Api();

  void _reload() => _key.currentState?.reload();

  Future<void> _createService(List<Map<String, dynamic>> hostels) async {
    if (hostels.isEmpty) return;
    final name = TextEditingController(), vehicle = TextEditingController(), driver = TextEditingController(), phone = TextEditingController(), cost = TextEditingController();
    String mode = 'shuttle';
    int hostelId = asInt(hostels.first['id'])!;
    final days = <String>{'Mon', 'Tue', 'Wed', 'Thu', 'Fri'};
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setLocal) => AlertDialog(
          title: const Text('New transport service'),
          content: SingleChildScrollView(
            child: Column(mainAxisSize: MainAxisSize.min, children: [
              if (hostels.length > 1)
                DropdownButtonFormField<int>(
                  initialValue: hostelId,
                  decoration: const InputDecoration(labelText: 'Hostel'),
                  items: hostels.map((h) => DropdownMenuItem(value: asInt(h['id']), child: Text('${h['name']}'))).toList(),
                  onChanged: (v) => setLocal(() => hostelId = v ?? hostelId),
                ),
              TextField(controller: name, decoration: const InputDecoration(labelText: 'Name *', hintText: 'e.g. Campus shuttle')),
              DropdownButtonFormField<String>(
                initialValue: mode,
                decoration: const InputDecoration(labelText: 'Mode'),
                items: const ['shuttle', 'bus', 'van', 'partner', 'information_only'].map((m) => DropdownMenuItem(value: m, child: Text(titleCase(m)))).toList(),
                onChanged: (v) => setLocal(() => mode = v ?? mode),
              ),
              TextField(controller: vehicle, decoration: const InputDecoration(labelText: 'Vehicle number')),
              TextField(controller: driver, inputFormatters: Validators.nameFormatters, decoration: const InputDecoration(labelText: 'Driver name')),
              TextField(controller: phone, keyboardType: TextInputType.phone, inputFormatters: Validators.phoneFormatters, decoration: const InputDecoration(labelText: 'Driver phone', hintText: '03XXXXXXXXX')),
              TextField(controller: cost, keyboardType: TextInputType.number, inputFormatters: Validators.digitsOnly, decoration: const InputDecoration(labelText: 'Monthly cost (PKR)')),
              const SizedBox(height: 8),
              Wrap(
                spacing: 4,
                children: ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
                    .map((d) => FilterChip(label: Text(d), selected: days.contains(d), onSelected: (v) => setLocal(() => v ? days.add(d) : days.remove(d))))
                    .toList(),
              ),
            ]),
          ),
          actions: [
            TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Cancel')),
            FilledButton(style: FilledButton.styleFrom(backgroundColor: FX.button), onPressed: () => Navigator.pop(ctx, true), child: const Text('Create')),
          ],
        ),
      ),
    );
    if (ok != true || name.text.trim().isEmpty || !mounted) return;
    final done = await runAction(
      context,
      () => _api.postJson('/api/staff/hostels/$hostelId/transport-services', {
        'name': name.text.trim(),
        'mode': mode,
        'vehicle_number': vehicle.text.trim().isEmpty ? null : vehicle.text.trim(),
        'driver_name': driver.text.trim().isEmpty ? null : driver.text.trim(),
        'driver_phone': phone.text.trim().isEmpty ? null : phone.text.trim(),
        'monthly_cost': num.tryParse(cost.text.trim()),
        'operating_days': days.toList(),
        'safety_features': const ['Verified driver', 'GPS tracked'],
      }),
      success: 'Transport service created',
    );
    if (done) _reload();
  }

  Future<void> _addStop(Map<String, dynamic> service) async {
    final name = TextEditingController(), lat = TextEditingController(), lng = TextEditingController();
    TimeOfDay? time;
    final stops = _api.listOf(service['stops']);
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setLocal) => AlertDialog(
          title: Text('Add stop to ${service['name']}'),
          content: Column(mainAxisSize: MainAxisSize.min, children: [
            TextField(controller: name, decoration: const InputDecoration(labelText: 'Stop name *', hintText: 'e.g. FAST main gate')),
            Row(children: [
              Expanded(child: Text(time == null ? 'No scheduled time' : 'At ${time!.format(ctx)}')),
              TextButton(
                onPressed: () async {
                  final t = await showTimePicker(context: ctx, initialTime: const TimeOfDay(hour: 8, minute: 0));
                  if (t != null) setLocal(() => time = t);
                },
                child: const Text('Set time'),
              ),
            ]),
            Row(children: [
              Expanded(child: TextField(controller: lat, decoration: const InputDecoration(labelText: 'Latitude'))),
              const SizedBox(width: 8),
              Expanded(child: TextField(controller: lng, decoration: const InputDecoration(labelText: 'Longitude'))),
            ]),
          ]),
          actions: [
            TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Cancel')),
            FilledButton(style: FilledButton.styleFrom(backgroundColor: FX.button), onPressed: () => Navigator.pop(ctx, true), child: const Text('Add stop')),
          ],
        ),
      ),
    );
    if (ok != true || name.text.trim().isEmpty || !mounted) return;
    final la = double.tryParse(lat.text.trim()), lo = double.tryParse(lng.text.trim());
    final done = await runAction(
      context,
      () => _api.postJson('/api/staff/transport-services/${service['id']}/stops', {
        'name': name.text.trim(),
        'stop_order': stops.length,
        if (time != null) 'scheduled_time': '${time!.hour.toString().padLeft(2, '0')}:${time!.minute.toString().padLeft(2, '0')}',
        if (la != null && lo != null) 'latitude': la,
        if (la != null && lo != null) 'longitude': lo,
      }),
      success: 'Stop added',
    );
    if (done) _reload();
  }

  Future<void> _assign(Map<String, dynamic> service, List<Map<String, dynamic>> residents) async {
    final stops = _api.listOf(service['stops']);
    final eligible = residents.where((r) => asInt(r['hostel_id']) == asInt(service['hostel_id'])).toList();
    if (eligible.isEmpty) {
      showSnack(context, 'No confirmed residents to assign.');
      return;
    }
    int student = asInt(eligible.first['id'])!;
    int? pickup = stops.isEmpty ? null : asInt(stops.first['id']);
    int? dropoff = stops.length < 2 ? null : asInt(stops.last['id']);
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setLocal) => AlertDialog(
          title: const Text('Assign resident'),
          content: Column(mainAxisSize: MainAxisSize.min, children: [
            DropdownButtonFormField<int>(
              initialValue: student,
              decoration: const InputDecoration(labelText: 'Resident'),
              items: eligible.map((r) => DropdownMenuItem(value: asInt(r['id']), child: Text('${r['name']}'))).toList(),
              onChanged: (v) => setLocal(() => student = v ?? student),
            ),
            if (stops.isNotEmpty) ...[
              DropdownButtonFormField<int?>(
                initialValue: pickup,
                decoration: const InputDecoration(labelText: 'Pickup stop'),
                items: stops.map((s) => DropdownMenuItem<int?>(value: asInt(s['id']), child: Text('${s['name']}'))).toList(),
                onChanged: (v) => setLocal(() => pickup = v),
              ),
              DropdownButtonFormField<int?>(
                initialValue: dropoff,
                decoration: const InputDecoration(labelText: 'Drop-off stop'),
                items: stops.map((s) => DropdownMenuItem<int?>(value: asInt(s['id']), child: Text('${s['name']}'))).toList(),
                onChanged: (v) => setLocal(() => dropoff = v),
              ),
            ],
          ]),
          actions: [
            TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Cancel')),
            FilledButton(style: FilledButton.styleFrom(backgroundColor: FX.button), onPressed: () => Navigator.pop(ctx, true), child: const Text('Assign')),
          ],
        ),
      ),
    );
    if (ok != true || !mounted) return;
    final done = await runAction(
      context,
      () => _api.postJson('/api/staff/transport-services/${service['id']}/assignments', {'student_user_id': student, 'pickup_stop_id': pickup, 'dropoff_stop_id': dropoff}),
      success: 'Resident assigned',
    );
    if (done) _reload();
  }

  Future<void> _tripEvent(Map<String, dynamic> assignment) async {
    final type = await showDialog<String>(
      context: context,
      builder: (ctx) => SimpleDialog(
        title: Text('Trip update for ${assignment['student_name']}'),
        children: ['departed', 'picked_up', 'arrived', 'dropped_off', 'delayed', 'cancelled']
            .map((t) => SimpleDialogOption(onPressed: () => Navigator.pop(ctx, t), child: Text(titleCase(t))))
            .toList(),
      ),
    );
    if (type == null || !mounted) return;
    await runAction(
      context,
      () => _api.postJsonKeyed('/api/staff/transport-assignments/${assignment['id']}/events', {'event_type': type, 'occurred_at': DateTime.now().toUtc().toIso8601String()}),
      success: 'Guardians notified: ${titleCase(type)}',
    );
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Transport',
      body: AsyncView<Map<String, dynamic>>(
      key: _key,
      loader: () async => _api.mapOf(await _api.getJson('/api/staff/transport-services')),
      builder: (context, data, reload) {
        final services = _api.listOf(data['services']);
        final hostels = _api.listOf(data['hostels']);
        final residents = _api.listOf(data['residents']);
        final newService = Padding(
          padding: const EdgeInsets.only(bottom: 10),
          child: FilledButton.icon(onPressed: () => _createService(hostels), icon: const Icon(Icons.add_rounded), label: const Text('New transport service')),
        );
        return services.isEmpty
              ? ListView(padding: const EdgeInsets.all(16), children: [newService, const EmptyState(icon: Icons.directions_bus_rounded, title: 'No transport services', message: 'Create a shuttle or bus service and add its stops.')])
              : ListView(
                  padding: const EdgeInsets.fromLTRB(16, 0, 16, 40),
                  children: [newService, ...services.map((s) {
                    final stops = _api.listOf(s['stops']);
                    final assignments = _api.listOf(s['assignments']);
                    return FeatureCard(
                      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                        Row(children: [
                          const Icon(Icons.directions_bus_rounded, color: FX.accent),
                          const SizedBox(width: 8),
                          Expanded(child: Text('${s['name']}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800, fontSize: 16))),
                          StatusChip('${s['mode']}', color: FX.accent),
                        ]),
                        Text(
                          [
                            if (s['vehicle_number'] != null) '${s['vehicle_number']}',
                            if (s['driver_name'] != null) 'Driver ${s['driver_name']} ${s['driver_phone'] ?? ''}',
                            if (s['monthly_cost'] != null) 'PKR ${s['monthly_cost']}/mo',
                            if (s['operating_days'] is List) (s['operating_days'] as List).join(', '),
                          ].join(' • '),
                          style: GoogleFonts.dmSans(fontSize: 13, color: FX.sub),
                        ),
                        const SizedBox(height: 8),
                        Text('Stops', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700)),
                        if (stops.isEmpty) const Text('No stops yet.'),
                        ...stops.map((st) => Padding(
                              padding: const EdgeInsets.symmetric(vertical: 2),
                              child: Row(children: [
                                CircleAvatar(radius: 11, backgroundColor: FX.button, child: Text('${(asInt(st['stop_order']) ?? 0) + 1}', style: const TextStyle(color: Colors.white, fontSize: 11))),
                                const SizedBox(width: 8),
                                Expanded(child: Text('${st['name']}${st['scheduled_time'] != null ? ' — ${st['scheduled_time'].toString().substring(0, 5)}' : ''}')),
                              ]),
                            )),
                        const SizedBox(height: 6),
                        Text('Residents (${assignments.length})', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700)),
                        ...assignments.map((a) => ListTile(
                              dense: true,
                              contentPadding: EdgeInsets.zero,
                              leading: const Icon(Icons.person_outline),
                              title: Text('${a['student_name']}'),
                              trailing: TextButton(onPressed: () => _tripEvent(a), child: const Text('Trip update')),
                            )),
                        Wrap(spacing: 6, children: [
                          TextButton.icon(onPressed: () => _addStop(s), icon: const Icon(Icons.add_location_alt_outlined, size: 18), label: const Text('Add stop')),
                          TextButton.icon(onPressed: () => _assign(s, residents), icon: const Icon(Icons.person_add_alt_1_outlined, size: 18), label: const Text('Assign resident')),
                        ]),
                      ]),
                    );
                  })],
                );
      },
      ),
    );
  }
}
