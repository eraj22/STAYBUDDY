import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_map/flutter_map.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:latlong2/latlong.dart';
import 'package:video_player/video_player.dart';
import '../../widgets/static_background.dart';

import '../../api.dart';

class ParentLocationScreen extends StatefulWidget {
  const ParentLocationScreen({super.key});

  @override
  State<ParentLocationScreen> createState() => _ParentLocationScreenState();
}

class _ParentLocationScreenState extends State<ParentLocationScreen> {
  static const Color _background = Color(0xFF063E40);
  static const Color _darkTeal = Color(0xFF074F51);
  static const Color _teal = Color(0xFF0A6B6E);
  static const Color _mint = Color(0xFF5DCAA5);
  static const Color _green = Color(0xFF35EE96);

  Timer? _refreshTimer;
  late VideoPlayerController _videoController;
  final MapController _mapController = MapController();
  List<Map<String, dynamic>> _children = [];
  Map<String, dynamic>? _location;
  // Round 19: the path travelled while sharing is on (oldest point first).
  List<LatLng> _route = const [];
  DateTime? _routeStart;
  int? _studentId;
  bool _loading = true;
  String? _error;

  @override
  void initState() {
    super.initState();
    _loadChildren();
    _refreshTimer = Timer.periodic(const Duration(seconds: 30), (_) => _loadLocation());
    _videoController = VideoPlayerController.asset('assets/images/background.mp4'); // background video replaced by a static image
  }

  @override
  void dispose() {
    _refreshTimer?.cancel();
    _videoController.dispose();
    super.dispose();
  }

  Future<void> _loadChildren() async {
    try {
      final children = (await Api().getParentChildren())
          .whereType<Map>()
          .map((item) => Map<String, dynamic>.from(item))
          .toList();
      if (!mounted) return;
      setState(() {
        _children = children;
        _studentId ??= children.isEmpty ? null : int.tryParse('${children.first['id']}');
      });
      await _loadLocation();
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _error = error.toString().replaceFirst('Exception: ', '');
        _loading = false;
      });
    }
  }

  Future<void> _loadLocation() async {
    final studentId = _studentId;
    if (studentId == null) {
      if (mounted) setState(() { _loading = false; _error = 'No linked resident found.'; });
      return;
    }
    try {
      final data = await Api().getParentChildLocation(studentId);
      if (!mounted) return;
      setState(() {
        final row = data['location'];
        _location = row is Map ? Map<String, dynamic>.from(row) : null;
        final points = data['route'] is List ? (data['route'] as List).whereType<Map>().toList() : const <Map>[];
        _route = [for (final p in points) LatLng(_number(p['latitude']), _number(p['longitude']))];
        _routeStart = points.isEmpty ? null : DateTime.tryParse('${points.first['reported_at']}')?.toLocal();
        _error = null;
        _loading = false;
      });
      // Round 22: follow the child — keep the newest position in view after
      // every refresh (the map only used it as the starting centre before).
      final loc = _location;
      if (loc != null) {
        try {
          _mapController.move(LatLng(_number(loc['latitude']), _number(loc['longitude'])), _mapZoom);
        } catch (_) {
          // The map is not on screen yet on the very first load.
        }
      }
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _location = null;
        _route = const [];
        _error = error.toString().replaceFirst('Exception: ', '');
        _loading = false;
      });
    }
  }

  bool get _hasRoute => _route.length >= 2;

  String _routeLabel() {
    if (!_hasRoute) return 'No movement recorded yet';
    const distance = Distance();
    var metres = 0.0;
    for (var i = 1; i < _route.length; i++) {
      metres += distance.as(LengthUnit.Meter, _route[i - 1], _route[i]);
    }
    final km = metres >= 1000 ? '${(metres / 1000).toStringAsFixed(1)} km' : '${metres.round()} m';
    final start = _routeStart;
    final since = start == null ? '' : ' since ${start.hour % 12 == 0 ? 12 : start.hour % 12}:${start.minute.toString().padLeft(2, '0')} ${start.hour >= 12 ? 'PM' : 'AM'}';
    return '$km travelled$since (green dot = start)';
  }

  double _number(dynamic value) => double.tryParse('${value ?? 0}') ?? 0;

  String _updatedAt() {
    final date = DateTime.tryParse(_location?['reported_at']?.toString() ?? '')?.toLocal();
    if (date == null) return 'Updated time unavailable';
    final hour = date.hour % 12 == 0 ? 12 : date.hour % 12;
    return 'Updated ${date.day.toString().padLeft(2, '0')}/${date.month.toString().padLeft(2, '0')}/${date.year} • $hour:${date.minute.toString().padLeft(2, '0')} ${date.hour >= 12 ? 'PM' : 'AM'}';
  }

  String _ageLabel() {
    final seconds = int.tryParse(_location?['age_seconds']?.toString() ?? '') ?? 0;
    if (seconds < 60) return 'Updated just now';
    if (seconds < 3600) return 'Updated ${seconds ~/ 60} min ago';
    if (seconds < 86400) return 'Updated ${seconds ~/ 3600} hr ago';
    return 'Updated ${seconds ~/ 86400} day(s) ago';
  }

  String _accuracyLabel() {
    final meters = _number(_location?['accuracy_m']);
    if (meters <= 0) return 'Not reported';
    if (meters <= 25) return '${meters.toStringAsFixed(0)} m • High accuracy';
    if (meters <= 75) return '${meters.toStringAsFixed(0)} m • Moderate accuracy';
    return '${meters.toStringAsFixed(0)} m • Approximate location';
  }

  void _changeZoom(double latitude, double longitude, double delta) {
    final nextZoom = (_mapZoom + delta).clamp(4.0, 19.0).toDouble();
    setState(() => _mapZoom = nextZoom);
    _mapController.move(LatLng(latitude, longitude), nextZoom);
  }

  double _mapZoom = 15;

  @override
  Widget build(BuildContext context) {
    final latitude = _number(_location?['latitude']);
    final longitude = _number(_location?['longitude']);
    final hasLocation = _location != null;
    final selectedChild = _children.where((child) => '${child['id']}' == '$_studentId').firstOrNull;
    final childName = selectedChild?['name']?.toString() ?? 'Your child';
    final sharingStatus = hasLocation
        ? (_location?['stale'] == true ? 'Location update is older than 5 minutes' : 'Location sharing is active')
        : 'Location sharing is not active';

    return Scaffold(
      backgroundColor: _background,
      body: Stack(children: [
        _buildBackground(),
        Positioned.fill(child: ColoredBox(color: Colors.black.withOpacity(.46))),
        SafeArea(child: Column(children: [
          _topBar(),
          Expanded(
            child: _loading
                ? const Center(child: CircularProgressIndicator(color: _mint))
                : RefreshIndicator(
                    color: _mint,
                    backgroundColor: _darkTeal,
                    onRefresh: _loadLocation,
                    child: SingleChildScrollView(
                      physics: const AlwaysScrollableScrollPhysics(parent: BouncingScrollPhysics()),
                      padding: const EdgeInsets.fromLTRB(18, 10, 18, 32),
                      child: Center(child: ConstrainedBox(
                        constraints: const BoxConstraints(maxWidth: 900),
                        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                          if (_children.length > 1) ...[_studentPicker(), const SizedBox(height: 14)],
                          _statusCard(childName, sharingStatus, hasLocation, _location?['stale'] != true),
                          const SizedBox(height: 16),
                          if (hasLocation) _mapCard(latitude, longitude) else _emptyLocationCard(),
                          const SizedBox(height: 15),
                          if (hasLocation) _detailsCard(latitude, longitude),
                          const SizedBox(height: 18),
                          _noticeCard(),
                        ]),
                      )),
                    ),
                  ),
          ),
        ])),
      ]),
    );
  }

  Widget _buildBackground() {
    if (!_videoController.value.isInitialized) return const Positioned.fill(child: AppStaticBackground());
    return Positioned.fill(child: FittedBox(
      fit: BoxFit.cover,
      child: SizedBox(width: _videoController.value.size.width, height: _videoController.value.size.height, child: VideoPlayer(_videoController)),
    ));
  }

  Widget _topBar() => Padding(
    padding: const EdgeInsets.fromLTRB(10, 8, 14, 8),
    child: Row(children: [
      IconButton(onPressed: () => Navigator.pop(context), icon: const Icon(Icons.arrow_back_ios_new_rounded, color: Colors.white, size: 20)),
      const SizedBox(width: 4),
      Expanded(child: Text('Live Location', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 18, fontWeight: FontWeight.w800))),
      IconButton(tooltip: 'Refresh location', onPressed: _loadLocation, icon: const Icon(Icons.refresh_rounded, color: _mint, size: 23)),
    ]),
  );

  Widget _studentPicker() => Container(
    width: double.infinity, padding: const EdgeInsets.symmetric(horizontal: 15), decoration: _cardDecoration(),
    child: DropdownButtonHideUnderline(child: DropdownButton<int>(
      isExpanded: true, value: _studentId, dropdownColor: _darkTeal, iconEnabledColor: _mint,
      style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13, fontWeight: FontWeight.w700),
      items: _children.map((child) => DropdownMenuItem(value: int.tryParse('${child['id']}'), child: Text(child['name']?.toString() ?? 'Resident'))).toList(),
      onChanged: (value) { if (value != null) { setState(() { _studentId = value; _loading = true; }); _loadLocation(); } },
    )),
  );

  Widget _statusCard(String childName, String status, bool hasLocation, bool fresh) => Container(
    width: double.infinity, padding: const EdgeInsets.all(17), decoration: _cardDecoration(highlight: true),
    child: Row(children: [
      Container(width: 54, height: 54, decoration: BoxDecoration(shape: BoxShape.circle, color: _teal.withOpacity(.32), border: Border.all(color: _mint.withOpacity(.55))), child: Icon(hasLocation ? Icons.location_on_rounded : Icons.location_off_rounded, color: hasLocation ? _mint : Colors.white54, size: 30)),
      const SizedBox(width: 13),
      Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Text(childName, style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 16)),
        const SizedBox(height: 4),
        Text(status, style: GoogleFonts.dmSans(color: hasLocation ? (fresh ? _mint : const Color(0xFFFFD166)) : Colors.white54, fontSize: 11, fontWeight: FontWeight.w600)),
        if (hasLocation) ...[const SizedBox(height: 3), Text(_ageLabel(), style: GoogleFonts.dmSans(color: Colors.white54, fontSize: 10))],
      ])),
      if (hasLocation) Container(width: 8, height: 8, decoration: BoxDecoration(color: fresh ? _green : const Color(0xFFFFD166), shape: BoxShape.circle)),
    ]),
  );

  Widget _mapCard(double latitude, double longitude) => ClipRRect(
    borderRadius: BorderRadius.circular(24),
    child: Container(height: 305, decoration: BoxDecoration(border: Border.all(color: _mint.withOpacity(.24)), borderRadius: BorderRadius.circular(24)), child: Stack(children: [
      FlutterMap(
        mapController: _mapController,
        options: MapOptions(
          initialCenter: LatLng(latitude, longitude),
          initialZoom: _mapZoom,
          // Show the whole route when there is one.
          initialCameraFit: _hasRoute ? CameraFit.coordinates(coordinates: [..._route, LatLng(latitude, longitude)], padding: const EdgeInsets.all(48), maxZoom: 17) : null,
        ),
        children: [
          TileLayer(urlTemplate: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png', userAgentPackageName: 'staybuddy_student'),
          if (_hasRoute)
            PolylineLayer(polylines: [
              Polyline(points: [..._route, LatLng(latitude, longitude)], strokeWidth: 5, color: const Color(0xFF1E88E5), borderStrokeWidth: 2, borderColor: Colors.white),
            ]),
          MarkerLayer(markers: [
            if (_hasRoute)
              Marker(
                point: _route.first,
                width: 22,
                height: 22,
                child: Container(decoration: BoxDecoration(shape: BoxShape.circle, color: _green, border: Border.all(color: Colors.white, width: 3))),
              ),
            Marker(point: LatLng(latitude, longitude), width: 58, height: 58, child: const Icon(Icons.location_pin, color: Color(0xFFFF5D57), size: 52)),
          ]),
        ],
      ),
      Positioned(right: 12, bottom: 12, child: Column(children: [
        _mapControl(Icons.add_rounded, () => _changeZoom(latitude, longitude, 1)),
        const SizedBox(height: 8),
        _mapControl(Icons.remove_rounded, () => _changeZoom(latitude, longitude, -1)),
      ])),
    ])),
  );

  Widget _mapControl(IconData icon, VoidCallback onTap) => Material(color: Colors.transparent, child: InkWell(onTap: onTap, borderRadius: BorderRadius.circular(13), child: Container(width: 40, height: 40, decoration: BoxDecoration(color: _darkTeal.withOpacity(.94), borderRadius: BorderRadius.circular(13), border: Border.all(color: _mint.withOpacity(.42))), child: Icon(icon, color: _mint, size: 21))));

  Widget _detailsCard(double latitude, double longitude) => Container(
    width: double.infinity, padding: const EdgeInsets.all(16), decoration: _cardDecoration(),
    child: Column(children: [
      _detailRow(Icons.location_searching_rounded, 'Coordinates', '${latitude.toStringAsFixed(5)}, ${longitude.toStringAsFixed(5)}'),
      const SizedBox(height: 12),
      _detailRow(Icons.gps_fixed_rounded, 'Accuracy', _accuracyLabel()),
      const SizedBox(height: 12),
      _detailRow(Icons.wifi_tethering_rounded, 'Sharing status', _location?['stale'] == true ? 'Last location is outdated — waiting for a new update' : 'Live sharing is active'),
      const SizedBox(height: 12),
      _detailRow(Icons.access_time_rounded, 'Last updated', _updatedAt()),
      const SizedBox(height: 12),
      _detailRow(Icons.route_rounded, 'Route', _routeLabel()),
    ]),
  );

  Widget _detailRow(IconData icon, String label, String value) => Row(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      Icon(icon, color: _mint, size: 18),
      const SizedBox(width: 10),
      Expanded(
        flex: 4,
        child: Text(label, style: GoogleFonts.dmSans(color: Colors.white54, fontSize: 11)),
      ),
      const SizedBox(width: 8),
      Expanded(
        flex: 6,
        child: Text(
          value,
          textAlign: TextAlign.end,
          softWrap: true,
          style: GoogleFonts.dmSans(color: Colors.white, fontSize: 11, fontWeight: FontWeight.w700, height: 1.35),
        ),
      ),
    ],
  );

  Widget _emptyLocationCard() => Container(
    width: double.infinity, padding: const EdgeInsets.symmetric(horizontal: 26, vertical: 42), decoration: _cardDecoration(),
    child: Column(children: [
      const Icon(Icons.location_off_outlined, color: _mint, size: 40), const SizedBox(height: 13),
      Text('No live location available', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w800)), const SizedBox(height: 6),
      Text(_error ?? 'Ask your child to enable location sharing from the Resident Portal.', textAlign: TextAlign.center, style: GoogleFonts.dmSans(color: Colors.white54, fontSize: 11, height: 1.45)),
    ]),
  );

  Widget _noticeCard() => Container(
    width: double.infinity, padding: const EdgeInsets.all(15),
    decoration: BoxDecoration(color: _teal.withOpacity(.18), borderRadius: BorderRadius.circular(18), border: Border.all(color: _mint.withOpacity(.17))),
    child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
      const Icon(Icons.privacy_tip_outlined, color: _mint, size: 20), const SizedBox(width: 10),
      Expanded(child: Text('Your child controls location sharing and can stop it at any time. The blue line is the route travelled since sharing started. This screen refreshes every 30 seconds while open.', style: GoogleFonts.dmSans(color: Colors.white60, fontSize: 11, height: 1.45))),
    ]),
  );

  BoxDecoration _cardDecoration({bool highlight = false}) => BoxDecoration(
    color: (highlight ? const Color(0xFF00645E) : Colors.black).withOpacity(highlight ? .75 : .30),
    borderRadius: BorderRadius.circular(22), border: Border.all(color: _mint.withOpacity(highlight ? .28 : .13)),
  );
}

extension _FirstOrNull<T> on Iterable<T> {
  T? get firstOrNull => isEmpty ? null : first;
}
