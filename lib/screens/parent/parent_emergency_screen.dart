import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_map/flutter_map.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:http/http.dart' as http;
import 'package:latlong2/latlong.dart';
import 'package:video_player/video_player.dart';
import '../../widgets/static_background.dart';

import '../../api.dart';
import 'parent_warden_chat_screen.dart';
import 'parent_child_chat_screen.dart';
import 'package:url_launcher/url_launcher.dart';

class ParentEmergencyScreen extends StatefulWidget {
  const ParentEmergencyScreen({super.key});

  @override
  State<ParentEmergencyScreen> createState() =>
      _ParentEmergencyScreenState();
}

class _ParentEmergencyScreenState
    extends State<ParentEmergencyScreen> {
  late VideoPlayerController _videoController;
  final MapController _alertMapController = MapController();
  double _alertMapZoom = 15;
  Map<String, dynamic>? _latestEmergency;
  String? _alertAddress;
  bool _loadingAlertAddress = false;
  bool _loadingEmergency = true;
  String? _emergencyLoadError;

  static const Color background = Color(0xFF063E40);
  static const Color darkTeal = Color(0xFF074F51);
  static const Color teal = Color(0xFF0A6B6E);
  static const Color mint = Color(0xFF5DCAA5);

  static const Color green = Color(0xFF35EE96);
  static const Color red = Color(0xFFFF6B6B);
  static const Color warning = Color(0xFFFFD166);

  @override
  void initState() {
    super.initState();
    _loadLatestEmergency();

    _videoController = VideoPlayerController.asset(
      'assets/images/background.mp4',
    ); // background video replaced by a static image
  }

  Future<void> _loadLatestEmergency() async {
    if (mounted) {
      setState(() {
        _loadingEmergency = true;
        _emergencyLoadError = null;
      });
    }
    try {
      final children = await Api().getParentChildren();
      final child = children.whereType<Map>().cast<Map>().firstWhere(
        (row) => row['id'] != null,
        orElse: () => const <String, dynamic>{},
      );
      final studentId = int.tryParse(child['id']?.toString() ?? '');
      if (studentId == null) {
        if (mounted) setState(() {
          _latestEmergency = null;
          _alertAddress = null;
          _loadingAlertAddress = false;
          _loadingEmergency = false;
        });
        return;
      }
      final rows = await Api().getParentChildEmergencies(studentId);
      // Round 19: once an emergency is resolved (or cancelled) it is no longer
      // shown to the guardian; only open alerts appear here.
      const openStatuses = {'active', 'acknowledged', 'escalated'};
      final matching = rows
          .whereType<Map>()
          .map((row) => Map<String, dynamic>.from(row))
          .where((row) => openStatuses.contains((row['status'] ?? 'active').toString().toLowerCase()))
          .toList();
      matching.sort((a, b) => DateTime.tryParse(b['created_at']?.toString() ?? '')?.compareTo(DateTime.tryParse(a['created_at']?.toString() ?? '') ?? DateTime(1970)) ?? -1);
      final latest = matching.isEmpty ? null : matching.first;
      if (mounted) setState(() {
        _latestEmergency = latest;
        _alertAddress = null;
        _loadingAlertAddress = false;
        _loadingEmergency = false;
      });
      final latitude = double.tryParse(latest?['latitude']?.toString() ?? '');
      final longitude = double.tryParse(latest?['longitude']?.toString() ?? '');
      if (latitude != null && longitude != null) {
        _loadAlertAddress(latitude, longitude, latest?['id']?.toString());
      }
    } catch (error) {
      if (mounted) setState(() {
        _latestEmergency = null;
        _alertAddress = null;
        _loadingAlertAddress = false;
        _loadingEmergency = false;
        _emergencyLoadError = error.toString();
      });
    }
  }

  Future<void> _loadAlertAddress(double latitude, double longitude, String? alertId) async {
    if (mounted) setState(() => _loadingAlertAddress = true);
    try {
      final uri = Uri.https('nominatim.openstreetmap.org', '/reverse', {
        'format': 'jsonv2',
        'lat': latitude.toString(),
        'lon': longitude.toString(),
        'zoom': '18',
        'addressdetails': '1',
      });
      final response = await http.get(
        uri,
        headers: const {'User-Agent': 'StayBuddy-App'},
      ).timeout(const Duration(seconds: 8));
      if (response.statusCode != 200) {
        if (mounted && _latestEmergency?['id']?.toString() == alertId) {
          setState(() => _loadingAlertAddress = false);
        }
        return;
      }
      final result = jsonDecode(response.body);
      final address = result is Map ? result['display_name']?.toString().trim() : null;
      if (mounted && _latestEmergency?['id']?.toString() == alertId) {
        setState(() {
          _alertAddress = address?.isNotEmpty == true ? address : null;
          _loadingAlertAddress = false;
        });
      }
    } catch (_) {
      if (mounted && _latestEmergency?['id']?.toString() == alertId) {
        setState(() => _loadingAlertAddress = false);
      }
    }
  }

  @override
  void dispose() {
    _videoController.dispose();
    super.dispose();
  }

  void _open(Widget screen) => Navigator.of(context).push(
        MaterialPageRoute(builder: (_) => screen),
      );

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: background,
      body: Stack(
        children: [
          _buildBackground(),

          Positioned.fill(
            child: Container(
              color: Colors.black.withOpacity(.46),
            ),
          ),

          SafeArea(
            child: Column(
              children: [
                _buildTopBar(),

                Expanded(
                  child: SingleChildScrollView(
                    physics: const BouncingScrollPhysics(),
                    padding: const EdgeInsets.fromLTRB(
                      18,
                      10,
                      18,
                      30,
                    ),
                    child: Center(
                      child: ConstrainedBox(
                        constraints: const BoxConstraints(
                          maxWidth: 900,
                        ),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            _buildEmergencyHeader(),

                            const SizedBox(height: 20),

                            _sectionTitle(
                              'Latest Alert',
                              'Most recent emergency activity from your child',
                            ),

                            const SizedBox(height: 12),

                            _buildLatestAlertCard(),

                            const SizedBox(height: 20),

                            _sectionTitle(
                              'Emergency Actions',
                              'Quick options available to you',
                            ),

                            const SizedBox(height: 12),

                            _buildQuickActions(),

                          ],
                        ),
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildBackground() {
    if (!_videoController.value.isInitialized) {
      return const Positioned.fill(child: AppStaticBackground());
    }

    return Positioned.fill(
      child: FittedBox(
        fit: BoxFit.cover,
        child: SizedBox(
          width: _videoController.value.size.width,
          height: _videoController.value.size.height,
          child: VideoPlayer(_videoController),
        ),
      ),
    );
  }

  Widget _buildTopBar() {
    return Padding(
      padding: const EdgeInsets.fromLTRB(
        10,
        8,
        18,
        8,
      ),
      child: Row(
        children: [
          IconButton(
            onPressed: () => Navigator.pop(context),
            icon: const Icon(
              Icons.arrow_back_ios_new_rounded,
              color: Colors.white,
              size: 20,
            ),
          ),

          const SizedBox(width: 4),

          Expanded(
            child: Text(
              'Emergency Alerts',
              overflow: TextOverflow.ellipsis,
              style: GoogleFonts.dmSans(
                color: Colors.white,
                fontSize: 18,
                fontWeight: FontWeight.w700,
              ),
            ),
          ),

          Container(
            width: 42,
            height: 42,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: red.withOpacity(.12),
              border: Border.all(
                color: red.withOpacity(.28),
              ),
            ),
            child: const Icon(
              Icons.emergency_outlined,
              color: red,
              size: 21,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildEmergencyHeader() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(20),
      decoration: BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [
            const Color(0xFF7A232B).withOpacity(.92),
            const Color(0xFF003B3B).withOpacity(.96),
          ],
        ),
        borderRadius: BorderRadius.circular(28),
        border: Border.all(
          color: red.withOpacity(.32),
        ),
        boxShadow: [
          BoxShadow(
            color: red.withOpacity(.12),
            blurRadius: 26,
            spreadRadius: 1,
          ),
        ],
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Container(
            width: 60,
            height: 60,
            decoration: BoxDecoration(
              color: red.withOpacity(.16),
              borderRadius: BorderRadius.circular(19),
              border: Border.all(
                color: red.withOpacity(.30),
              ),
            ),
            child: const Icon(
              Icons.sos_rounded,
              color: Colors.white,
              size: 31,
            ),
          ),

          const SizedBox(width: 14),

          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'Child Emergency Alerts',
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 18,
                    fontWeight: FontWeight.w800,
                  ),
                ),

                const SizedBox(height: 5),

                Text(
                  'You will be notified immediately when your child sends an emergency alert.',
                  style: GoogleFonts.dmSans(
                    color: Colors.white70,
                    fontSize: 11,
                    height: 1.45,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _sectionTitle(
    String title,
    String subtitle,
  ) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          title,
          style: GoogleFonts.dmSans(
            color: Colors.white,
            fontSize: 18,
            fontWeight: FontWeight.w800,
          ),
        ),

        const SizedBox(height: 2),

        Text(
          subtitle,
          style: GoogleFonts.dmSans(
            color: Colors.white38,
            fontSize: 11,
          ),
        ),
      ],
    );
  }

  Widget _buildLatestAlertCard() {
    if (_loadingEmergency) {
      return _incidentMessageCard(
        icon: Icons.hourglass_top_rounded,
        message: 'Loading your child’s emergency information…',
      );
    }
    if (_emergencyLoadError != null) {
      return _incidentMessageCard(
        icon: Icons.cloud_off_rounded,
        message: 'Emergency information could not be loaded.',
        action: TextButton.icon(
          onPressed: _loadLatestEmergency,
          icon: const Icon(Icons.refresh_rounded, color: mint, size: 18),
          label: Text('Try again', style: GoogleFonts.dmSans(color: mint)),
        ),
      );
    }
    final alert = _latestEmergency;
    if (alert == null) {
      return _incidentMessageCard(
        icon: Icons.verified_user_outlined,
        message: 'No active emergency. Alerts disappear from here once they are resolved.',
      );
    }

    final createdAt = DateTime.tryParse(alert['created_at']?.toString() ?? '')?.toLocal();
    final latitude = double.tryParse(alert['latitude']?.toString() ?? '');
    final longitude = double.tryParse(alert['longitude']?.toString() ?? '');
    final hasLocation = latitude != null && longitude != null;
    final accuracy = double.tryParse(alert['location_accuracy_m']?.toString() ?? '');
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(17),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(.32),
        borderRadius: BorderRadius.circular(22),
        border: Border.all(color: red.withOpacity(.32)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Container(
                width: 46,
                height: 46,
                decoration: BoxDecoration(
                  color: red.withOpacity(.12),
                  borderRadius: BorderRadius.circular(14),
                ),
                child: const Icon(Icons.emergency_rounded, color: red, size: 24),
              ),
              const SizedBox(width: 11),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Emergency alert',
                      style: GoogleFonts.dmSans(color: Colors.white, fontSize: 14, fontWeight: FontWeight.w800),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      (alert['student_name'] ?? 'Your child').toString() + ' • ' + (alert['hostel_name'] ?? 'Hostel').toString(),
                      style: GoogleFonts.dmSans(color: Colors.white60, fontSize: 11),
                    ),
                  ],
                ),
              ),
            ],
          ),
          if (createdAt != null) ...[
            const SizedBox(height: 15),
            _alertDetailRow(
              icon: Icons.schedule_rounded,
              label: 'Reported',
              value: _formatIncidentDate(createdAt),
              color: mint,
            ),
          ],
          if ((alert['description']?.toString().trim().isNotEmpty ?? false)) ...[
            const SizedBox(height: 8),
            Text('Message from resident', style: GoogleFonts.dmSans(color: mint, fontSize: 11, fontWeight: FontWeight.w700)),
            const SizedBox(height: 5),
            Text(alert['description'].toString(), style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 12, height: 1.45)),
          ],
          const SizedBox(height: 13),
          Divider(color: Colors.white.withOpacity(.09), height: 1),
          _alertDetailRow(
            icon: Icons.badge_outlined,
            label: 'Resident',
            value: alert['student_name']?.toString() ?? 'Linked child',
            color: mint,
          ),
          Divider(color: Colors.white.withOpacity(.07), height: 1),
          const SizedBox(height: 14),
          Text('Location at alert time', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13, fontWeight: FontWeight.w800)),
          const SizedBox(height: 4),
          Text(
            'A one-time location captured when the resident sent this alert. This is separate from live location sharing.',
            style: GoogleFonts.dmSans(color: Colors.white54, fontSize: 11, height: 1.4),
          ),
          const SizedBox(height: 10),
          if (hasLocation)
            _alertLocationMap(latitude: latitude, longitude: longitude)
          else
            Container(
              width: double.infinity,
              padding: const EdgeInsets.all(14),
              decoration: BoxDecoration(color: background.withOpacity(.8), borderRadius: BorderRadius.circular(15), border: Border.all(color: Colors.white.withOpacity(.08))),
              child: Row(children: [
                const Icon(Icons.location_off_outlined, color: warning, size: 20),
                const SizedBox(width: 9),
                Expanded(child: Text('No location was captured when this alert was sent.', style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 12, height: 1.4))),
              ]),
            ),
          if (hasLocation) ...[
            const SizedBox(height: 8),
            _alertAddressCard(),
            const SizedBox(height: 8),
            _alertDetailRow(
              icon: Icons.location_on_outlined,
              label: 'Coordinates',
              value: '${latitude.toStringAsFixed(5)}, ${longitude.toStringAsFixed(5)}',
              color: mint,
            ),
            if (accuracy != null) ...[
              Divider(color: Colors.white.withOpacity(.07), height: 1),
              _alertDetailRow(
                icon: Icons.gps_fixed_rounded,
                label: 'Accuracy',
                value: 'Within ${accuracy.round()} m',
                color: mint,
              ),
            ],
          ],
        ],
      ),
    );
  }

  Widget _alertAddressCard() {
    final address = _alertAddress;
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(13),
      decoration: BoxDecoration(
        color: background.withOpacity(.8),
        borderRadius: BorderRadius.circular(15),
        border: Border.all(color: Colors.white.withOpacity(.08)),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Icon(Icons.place_outlined, color: mint, size: 19),
          const SizedBox(width: 9),
          Expanded(
            child: Text(
              _loadingAlertAddress
                  ? 'Finding the address…'
                  : (address ?? 'Address unavailable. Use the map pin and coordinates below.'),
              softWrap: true,
              style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 12, height: 1.45),
            ),
          ),
        ],
      ),
    );
  }

  Widget _alertLocationMap({required double? latitude, required double? longitude}) {
    final point = LatLng(latitude!, longitude!);
    return ClipRRect(
      borderRadius: BorderRadius.circular(16),
      child: SizedBox(
        height: 190,
        child: Stack(
          children: [
            FlutterMap(
              mapController: _alertMapController,
              options: MapOptions(initialCenter: point, initialZoom: _alertMapZoom),
              children: [
                TileLayer(
                  urlTemplate: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
                  userAgentPackageName: 'staybuddy_student',
                ),
                MarkerLayer(markers: [
                  Marker(
                    point: point,
                    width: 42,
                    height: 48,
                    child: const Icon(Icons.location_pin, color: red, size: 42),
                  ),
                ]),
              ],
            ),
            Positioned(
              right: 10,
              bottom: 10,
              child: Column(
                children: [
                  _mapZoomButton(point, Icons.add_rounded, 1),
                  const SizedBox(height: 7),
                  _mapZoomButton(point, Icons.remove_rounded, -1),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _mapZoomButton(LatLng point, IconData icon, double change) {
    return Material(
      color: background.withOpacity(.94),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(11),
        side: BorderSide(color: mint.withOpacity(.45)),
      ),
      child: InkWell(
        borderRadius: BorderRadius.circular(11),
        onTap: () {
          final nextZoom = (_alertMapZoom + change).clamp(3.0, 19.0).toDouble();
          setState(() => _alertMapZoom = nextZoom);
          _alertMapController.move(point, nextZoom);
        },
        child: SizedBox(
          width: 38,
          height: 38,
          child: Icon(icon, color: mint, size: 22),
        ),
      ),
    );
  }

  Widget _incidentMessageCard({required IconData icon, required String message, Widget? action}) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(.28),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: mint.withOpacity(.18)),
      ),
      child: Row(
        children: [
          Icon(icon, color: mint, size: 22),
          const SizedBox(width: 11),
          Expanded(child: Text(message, style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 12, height: 1.4))),
          if (action != null) action,
        ],
      ),
    );
  }

  String _formatIncidentDate(DateTime date) {
    const weekdays = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
    const months = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
    final hour = date.hour % 12 == 0 ? 12 : date.hour % 12;
    final minute = date.minute.toString().padLeft(2, '0');
    return weekdays[date.weekday - 1] + ', ' + date.day.toString() + ' ' + months[date.month - 1] + ' ' + date.year.toString() + ' • ' + hour.toString() + ':' + minute + ' ' + (date.hour >= 12 ? 'PM' : 'AM');
  }
  Widget _alertDetailRow({
    required IconData icon,
    required String label,
    required String value,
    required Color color,
  }) {
    return Padding(
      padding: const EdgeInsets.symmetric(
        vertical: 12,
      ),
      child: Row(
        children: [
          Container(
            width: 37,
            height: 37,
            decoration: BoxDecoration(
              color: color.withOpacity(.07),
              borderRadius: BorderRadius.circular(12),
            ),
            child: Icon(
              icon,
              color: color,
              size: 18,
            ),
          ),

          const SizedBox(width: 11),

          Expanded(
            child: Text(
              label,
              style: GoogleFonts.dmSans(
                color: Colors.white54,
                fontSize: 12,
              ),
            ),
          ),

          const SizedBox(width: 8),

          Flexible(
            child: Text(
              value,
              maxLines: 4,
              overflow: TextOverflow.visible,
              softWrap: true,
              textAlign: TextAlign.end,
              style: GoogleFonts.dmSans(
                color: color == green ? green : Colors.white,
                fontSize: 12,
                fontWeight: FontWeight.w700,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildQuickActions() {
    return Column(
      children: [
        Row(
          children: [
            Expanded(
              child: _quickAction(
                icon: Icons.support_agent_rounded,
                title: 'Message Warden',
                color: warning,
                onTap: () => _open(const ParentWardenChatScreen()),
              ),
            ),

            const SizedBox(width: 10),

            Expanded(
              child: _quickAction(
                icon: Icons.chat_bubble_outline_rounded,
                title: 'Message Child',
                color: teal,
                onTap: () => _open(const ParentChildChatScreen()),
              ),
            ),
          ],
        ),

        const SizedBox(height: 10),

        Row(
          children: [
            Expanded(
              child: _quickAction(
                icon: Icons.call_rounded,
                title: 'Call Warden',
                color: warning,
                onTap: () => _callContact(warden: true),
              ),
            ),

            const SizedBox(width: 10),

            Expanded(
              child: _quickAction(
                icon: Icons.phone_in_talk_rounded,
                title: 'Call Child',
                color: mint,
                onTap: () => _callContact(warden: false),
              ),
            ),
          ],
        ),
      ],
    );
  }

  /// Calls the hostel warden or the child directly. If the hostel has more
  /// than one warden with a phone number, the parent picks one.
  Future<void> _callContact({required bool warden}) async {
    void say(String text) {
      if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(text)));
    }
    try {
      final children = await Api().parentChildren();
      if (children.isEmpty) return say('No linked child was found.');
      final info = await Api().parentChildHostel(int.parse('${children.first['id']}'));
      if (!mounted) return;
      if (!warden) {
        final student = Api().mapOf(info['student']);
        final phone = (student['phone'] ?? '').toString().trim();
        if (phone.isEmpty) return say('Your child has no phone number on file.');
        await launchUrl(Uri.parse('tel:$phone'));
        return;
      }
      final wardens = Api().listOf(info['wardens']).where((w) => (w['phone'] ?? '').toString().trim().isNotEmpty).toList();
      if (wardens.isEmpty) return say('No warden phone number is on file for this hostel.');
      if (wardens.length == 1) {
        await launchUrl(Uri.parse('tel:${wardens.first['phone']}'));
        return;
      }
      await showModalBottomSheet(
        context: context,
        builder: (ctx) => SafeArea(
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            const SizedBox(height: 8),
            ...wardens.map((w) => ListTile(
                  leading: const Icon(Icons.support_agent_rounded),
                  title: Text('Call warden ${w['name']}'),
                  subtitle: Text('${w['phone']}'),
                  onTap: () => launchUrl(Uri.parse('tel:${w['phone']}')),
                )),
          ]),
        ),
      );
    } catch (error) {
      say(error.toString().replaceFirst('Exception: ', ''));
    }
  }

  // ignore: unused_element
  Future<void> _showCallOptions() async {
    try {
      final children = await Api().parentChildren();
      if (children.isEmpty) return;
      final info = await Api().parentChildHostel(int.parse('${children.first['id']}'));
      if (!mounted) return;
      final student = Api().mapOf(info['student']);
      final wardens = Api().listOf(info['wardens']);
      await showModalBottomSheet(
        context: context,
        builder: (ctx) => SafeArea(
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            const SizedBox(height: 8),
            if (student['phone'] != null)
              ListTile(
                leading: const Icon(Icons.person_rounded),
                title: Text('Call ${student['name']}'),
                subtitle: Text('${student['phone']}'),
                onTap: () => launchUrl(Uri.parse('tel:${student['phone']}')),
              ),
            ...wardens.where((w) => w['phone'] != null).map((w) => ListTile(
                  leading: const Icon(Icons.support_agent_rounded),
                  title: Text('Call warden ${w['name']}'),
                  subtitle: Text('${w['phone']}'),
                  onTap: () => launchUrl(Uri.parse('tel:${w['phone']}')),
                )),
            ListTile(
              leading: const Icon(Icons.local_hospital_outlined),
              title: const Text('Call Rescue 1122'),
              onTap: () => launchUrl(Uri.parse('tel:1122')),
            ),
          ]),
        ),
      );
    } catch (error) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))));
    }
  }

  Widget _quickAction({
    required IconData icon,
    required String title,
    required Color color,
    required VoidCallback onTap,
  }) {
    return Material(
      color: Colors.transparent,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(18),
        child: Container(
          padding: const EdgeInsets.symmetric(
            horizontal: 12,
            vertical: 15,
          ),
          decoration: BoxDecoration(
            color: Colors.black.withOpacity(.32),
            borderRadius: BorderRadius.circular(18),
            border: Border.all(
              color: color.withOpacity(.14),
            ),
          ),
          child: Column(
            children: [
              Container(
                width: 43,
                height: 43,
                decoration: BoxDecoration(
                  color: color.withOpacity(.10),
                  borderRadius: BorderRadius.circular(13),
                ),
                child: Icon(
                  icon,
                  color: color,
                  size: 21,
                ),
              ),

              const SizedBox(height: 9),

              Text(
                title,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: GoogleFonts.dmSans(
                  color: Colors.white,
                  fontSize: 11,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }


}
