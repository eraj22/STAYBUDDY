import 'package:flutter/material.dart';
import 'package:flutter_map/flutter_map.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:latlong2/latlong.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';
import 'parent_child_switcher.dart';

/// P-7: safe zones (geofences) on a map — add, edit, delete — plus the
/// child's shared location history and geofence entry/exit events.
class ParentSafeZonesScreen extends StatefulWidget {
  const ParentSafeZonesScreen({super.key});

  @override
  State<ParentSafeZonesScreen> createState() => _ParentSafeZonesScreenState();
}

class _ParentSafeZonesScreenState extends State<ParentSafeZonesScreen> with ParentChildState, SingleTickerProviderStateMixin {
  late final TabController _tabs = TabController(length: 3, vsync: this);
  final _map = MapController();
  List<Map<String, dynamic>> _zones = [];
  List<Map<String, dynamic>> _history = [];
  List<Map<String, dynamic>> _events = [];
  String? _historyError;
  String? _eventsError;
  bool _loading = true;
  LatLng _center = const LatLng(31.4815, 74.3030);

  @override
  void initState() {
    super.initState();
    loadChildren().then((_) => _load());
  }

  @override
  void dispose() {
    _tabs.dispose();
    super.dispose();
  }

  @override
  void onChildChanged() => _load();

  Future<void> _load() async {
    final id = childId;
    if (id == null) {
      setState(() => _loading = false);
      return;
    }
    setState(() => _loading = true);
    final api = Api();
    List<Map<String, dynamic>> zones = [], history = [], events = [];
    String? hErr, eErr;
    try {
      zones = (await api.geofences(id)).where((z) => z['active'] != false).toList();
    } catch (_) {}
    try {
      history = await api.locationHistory(id);
    } catch (e) {
      hErr = errorText(e);
    }
    try {
      events = await api.geofenceEvents(id);
    } catch (e) {
      eErr = errorText(e);
    }
    try {
      if (history.isEmpty && zones.isEmpty) {
        final info = await api.parentChildHostel(id);
        final h = api.mapOf(info['hostel']);
        final lat = asDouble(h['latitude']), lng = asDouble(h['longitude']);
        if (lat != null && lng != null) _center = LatLng(lat, lng);
      }
    } catch (_) {}
    if (!mounted) return;
    setState(() {
      _zones = zones;
      _history = history;
      _events = events;
      _historyError = hErr;
      _eventsError = eErr;
      _loading = false;
      if (history.isNotEmpty) {
        _center = LatLng(asDouble(history.first['latitude'])!, asDouble(history.first['longitude'])!);
      } else if (zones.isNotEmpty) {
        _center = LatLng(asDouble(zones.first['latitude'])!, asDouble(zones.first['longitude'])!);
      }
    });
    try {
      _map.move(_center, 14);
    } catch (_) {}
  }

  Future<void> _editZone({Map<String, dynamic>? zone, LatLng? at}) async {
    final name = TextEditingController(text: zone?['name']?.toString() ?? '');
    double radius = (asDouble(zone?['radius_m']) ?? 300).clamp(50, 5000).toDouble();
    final point = at ?? LatLng(asDouble(zone?['latitude']) ?? _center.latitude, asDouble(zone?['longitude']) ?? _center.longitude);
    final result = await showDialog<String>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setLocal) => AlertDialog(
          title: Text(zone == null ? 'New safe zone' : 'Edit safe zone'),
          content: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
            TextField(controller: name, decoration: const InputDecoration(labelText: 'Name', hintText: 'e.g. Hostel, University, Home')),
            const SizedBox(height: 10),
            Text('Radius: ${radius.round()} m'),
            Slider(value: radius, min: 50, max: 2000, divisions: 39, activeColor: FX.accent, onChanged: (v) => setLocal(() => radius = v)),
            Text('Centre: ${point.latitude.toStringAsFixed(5)}, ${point.longitude.toStringAsFixed(5)}', style: GoogleFonts.dmSans(fontSize: 12, color: FX.muted)),
          ]),
          actions: [
            if (zone != null) TextButton(onPressed: () => Navigator.pop(ctx, 'delete'), style: TextButton.styleFrom(foregroundColor: FX.danger), child: const Text('Delete')),
            TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Cancel')),
            FilledButton(style: FilledButton.styleFrom(backgroundColor: FX.button), onPressed: () => Navigator.pop(ctx, 'save'), child: const Text('Save')),
          ],
        ),
      ),
    );
    if (result == null || !mounted) return;
    final api = Api();
    bool ok;
    if (result == 'delete') {
      ok = await runAction(context, () => api.deleteGeofence(childId!, asInt(zone!['id'])!), success: 'Safe zone deleted');
    } else {
      if (name.text.trim().isEmpty) return;
      ok = await runAction(
        context,
        () => zone == null
            ? api.createGeofence(childId!, name: name.text.trim(), latitude: point.latitude, longitude: point.longitude, radiusM: radius.round())
            : api.updateGeofence(childId!, asInt(zone['id'])!, name: name.text.trim(), latitude: point.latitude, longitude: point.longitude, radiusM: radius.round()),
        success: zone == null ? 'Safe zone added' : 'Safe zone updated',
      );
    }
    if (ok) _load();
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Safe zones & location',
      bottom: TabBar(controller: _tabs, labelColor: FX.accent, indicatorColor: FX.accent, tabs: const [Tab(text: 'Safe zones'), Tab(text: 'History'), Tab(text: 'Entry / exit')]),
      body: !childrenLoaded || _loading
          ? const Center(child: CircularProgressIndicator(color: FX.accent))
          : childId == null
              ? noChild()
              : Column(children: [
                  const SizedBox(height: 8),
                  childHeader(),
                  Expanded(child: TabBarView(controller: _tabs, physics: const NeverScrollableScrollPhysics(), children: [_zonesTab(), _historyTab(), _eventsTab()])),
                ]),
    );
  }

  Widget _mapView({bool showHistory = false}) {
    final trail = _history.map((h) => LatLng(asDouble(h['latitude'])!, asDouble(h['longitude'])!)).toList();
    return FlutterMap(
      mapController: _map,
      options: MapOptions(initialCenter: _center, initialZoom: 14, onLongPress: showHistory ? null : (_, p) => _editZone(at: p)),
      children: [
        TileLayer(urlTemplate: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png', userAgentPackageName: 'staybuddy_parent'),
        CircleLayer(
          circles: _zones
              .map((z) => CircleMarker(
                    point: LatLng(asDouble(z['latitude'])!, asDouble(z['longitude'])!),
                    radius: asDouble(z['radius_m']) ?? 200,
                    useRadiusInMeter: true,
                    color: FX.accent.withValues(alpha: 0.18),
                    borderColor: FX.accent,
                    borderStrokeWidth: 2,
                  ))
              .toList(),
        ),
        if (showHistory && trail.length > 1) PolylineLayer(polylines: [Polyline(points: trail, strokeWidth: 4, color: FX.purple)]),
        MarkerLayer(markers: [
          ..._zones.map((z) => Marker(
                point: LatLng(asDouble(z['latitude'])!, asDouble(z['longitude'])!),
                width: 120,
                height: 40,
                child: GestureDetector(
                  onTap: () => _editZone(zone: z),
                  child: Column(children: [
                    const Icon(Icons.shield_rounded, color: FX.accent, size: 22),
                    Text('${z['name']}', overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(fontSize: 10.5, fontWeight: FontWeight.w800, color: AppTheme.tealDeep)),
                  ]),
                ),
              )),
          if (showHistory && trail.isNotEmpty)
            Marker(point: trail.first, width: 36, height: 36, child: const Icon(Icons.person_pin_circle_rounded, color: FX.purple, size: 36)),
        ]),
      ],
    );
  }

  Widget _zonesTab() {
    return Column(children: [
      Expanded(flex: 3, child: ClipRRect(borderRadius: BorderRadius.circular(16), child: _mapView())),
      Padding(
        padding: const EdgeInsets.fromLTRB(16, 8, 16, 0),
        child: Row(children: [
          Expanded(child: Text('Long-press the map to add a zone. Tap a zone to edit or delete.', style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub))),
          FilledButton.icon(
            style: FilledButton.styleFrom(backgroundColor: FX.button),
            onPressed: () => _editZone(at: _map.camera.center),
            icon: const Icon(Icons.add_location_alt_rounded, size: 18),
            label: const Text('Add here'),
          ),
        ]),
      ),
      Expanded(
        flex: 2,
        child: _zones.isEmpty
            ? const EmptyState(icon: Icons.shield_outlined, title: 'No safe zones yet', message: 'Add the hostel, university or home as safe zones. Your child must enable geofencing in location sharing.')
            : ListView(
                padding: const EdgeInsets.all(16),
                children: _zones
                    .map((z) => FeatureCard(
                          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 2),
                          child: ListTile(
                            contentPadding: EdgeInsets.zero,
                            leading: const Icon(Icons.shield_rounded, color: FX.accent),
                            title: Text('${z['name']}'),
                            subtitle: Text('Radius ${z['radius_m']} m'),
                            trailing: const Icon(Icons.edit_outlined),
                            onTap: () {
                              _map.move(LatLng(asDouble(z['latitude'])!, asDouble(z['longitude'])!), 15);
                              _editZone(zone: z);
                            },
                          ),
                        ))
                    .toList(),
              ),
      ),
    ]);
  }

  Widget _historyTab() {
    if (_historyError != null && _history.isEmpty) {
      return EmptyState(icon: Icons.location_off_rounded, title: 'Location history unavailable', message: '$_historyError. Your child controls history sharing from their app.');
    }
    return Column(children: [
      Expanded(flex: 3, child: ClipRRect(borderRadius: BorderRadius.circular(16), child: _mapView(showHistory: true))),
      Expanded(
        flex: 2,
        child: ListView(
          padding: const EdgeInsets.all(16),
          children: _history
              .map((h) => ListTile(
                    dense: true,
                    leading: const Icon(Icons.location_history_rounded, color: FX.purple),
                    title: Text(fmtDate(h['reported_at'], time: true)),
                    subtitle: Text('${asDouble(h['latitude'])!.toStringAsFixed(5)}, ${asDouble(h['longitude'])!.toStringAsFixed(5)}${h['accuracy_m'] != null ? ' • ±${asDouble(h['accuracy_m'])!.round()} m' : ''}'),
                  ))
              .toList(),
        ),
      ),
    ]);
  }

  Widget _eventsTab() {
    if (_eventsError != null && _events.isEmpty) {
      return EmptyState(icon: Icons.notifications_off_outlined, title: 'No geofence events', message: '$_eventsError.');
    }
    if (_events.isEmpty) return const EmptyState(icon: Icons.shield_outlined, title: 'No entry or exit events yet');
    return ListView(
      padding: const EdgeInsets.all(16),
      children: _events
          .map((e) => FeatureCard(
                padding: const EdgeInsets.all(12),
                child: Row(children: [
                  Icon(e['event_type'] == 'entered' || e['event_type'] == 'enter' ? Icons.login_rounded : Icons.logout_rounded,
                      color: e['event_type'] == 'entered' || e['event_type'] == 'enter' ? FX.ok : FX.warn),
                  const SizedBox(width: 10),
                  Expanded(child: Text('${titleCase(e['event_type'])} ${e['geofence_name'] ?? 'safe zone'}\n${fmtDate(e['occurred_at'], time: true)}')),
                ]),
              ))
          .toList(),
    );
  }
}
