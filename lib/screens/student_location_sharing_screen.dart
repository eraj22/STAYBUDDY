import 'dart:async';

import 'package:flutter/material.dart';
import 'package:geolocator/geolocator.dart';
import 'package:google_fonts/google_fonts.dart';

import '../api.dart';
import '../services/location_service.dart';
import '../theme.dart';
import '../widgets/responsive_shell.dart';
import '../widgets/video_background.dart';

class StudentLocationSharingScreen extends StatefulWidget {
  const StudentLocationSharingScreen({super.key});

  @override
  State<StudentLocationSharingScreen> createState() =>
      _StudentLocationSharingScreenState();
}

class _StudentLocationSharingScreenState
    extends State<StudentLocationSharingScreen> {
  StreamSubscription<Position>? _positionSubscription;
  int? _sessionId;
  int _duration = 480;
  bool _alwaysOn = false;
  bool _historyEnabled = false;
  bool _geofencingEnabled = false;
  bool _loading = true;
  bool _saving = false;
  String? _message;

  @override
  void initState() {
    super.initState();
    _loadSession();
  }

  @override
  void dispose() {
    _positionSubscription?.cancel();
    super.dispose();
  }

  Future<void> _loadSession() async {
    try {
      final sessions = await Api().getStudentLocationSharingSessions();
      final now = DateTime.now();
      final active = sessions.whereType<Map>().map(Map<String, dynamic>.from).where((item) {
        final revoked = item['revoked_at'];
        final rawExpiry = item['expires_at'];
        final expires = rawExpiry == null
            ? null
            : DateTime.tryParse('$rawExpiry')?.toLocal();
        return revoked == null &&
            (rawExpiry == null || (expires != null && expires.isAfter(now)));
      }).cast<Map<String, dynamic>>().firstOrNull;
      if (active != null) {
        _sessionId = int.tryParse('${active['id']}');
        _alwaysOn = active['expires_at'] == null;
        _historyEnabled = active['history_enabled'] == true;
        _geofencingEnabled = active['geofencing_enabled'] == true;
        _startPositionUpdates();
      }
    } catch (_) {
      _message = 'Location sharing status could not be loaded.';
    }
    if (mounted) setState(() => _loading = false);
  }

  Future<void> _startSharing() async {
    setState(() {
      _saving = true;
      _message = null;
    });
    try {
      final allowed = await LocationService.ensurePermission();
      if (!allowed) throw Exception('Allow location access to start sharing.');
      final response = await Api().startStudentLocationSharing(
        durationMinutes: _duration,
        historyEnabled: _historyEnabled,
        geofencingEnabled: _geofencingEnabled,
      );
      _sessionId = int.tryParse('${response['session']?['id']}');
      _alwaysOn = _duration == 0;
      if (_sessionId == null) throw Exception('Location session could not start.');
      await _sendCurrentLocation();
      await _startPositionUpdates();
      if (mounted) setState(() => _message = 'Location sharing is active.');
    } catch (error) {
      if (mounted) {
        setState(() => _message = error.toString().replaceFirst('Exception: ', ''));
      }
    } finally {
      if (mounted) setState(() => _saving = false);
    }
  }

  Future<void> _startPositionUpdates() async {
    await _positionSubscription?.cancel();
    if (_sessionId == null) return;
    _positionSubscription = Geolocator.getPositionStream(
      locationSettings: const LocationSettings(
        accuracy: LocationAccuracy.high,
        distanceFilter: 25,
      ),
    ).listen((position) => _sendPosition(position));
  }

  Future<void> _sendCurrentLocation() async {
    final position = await LocationService.getCurrentPosition();
    if (position != null) await _sendPosition(position);
  }

  Future<void> _sendPosition(Position position) async {
    final sessionId = _sessionId;
    if (sessionId == null) return;
    try {
      await Api().sendStudentLocationUpdate(
        sessionId: sessionId,
        latitude: position.latitude,
        longitude: position.longitude,
        accuracyMeters: position.accuracy,
      );
      if (mounted) setState(() => _message = 'Last location sent just now.');
    } catch (_) {
      // A later GPS reading can recover from a temporary connectivity issue.
    }
  }

  Future<void> _stopSharing() async {
    final sessionId = _sessionId;
    if (sessionId == null) return;
    setState(() => _saving = true);
    try {
      await Api().revokeStudentLocationSharing(sessionId);
      await _positionSubscription?.cancel();
      _positionSubscription = null;
      if (mounted) {
        setState(() {
          _sessionId = null;
          _alwaysOn = false;
          _message = 'Location sharing stopped.';
        });
      }
    } catch (error) {
      if (mounted) setState(() => _message = error.toString().replaceFirst('Exception: ', ''));
    } finally {
      if (mounted) setState(() => _saving = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final active = _sessionId != null;
    return ResponsiveShell(
      child: Scaffold(
        backgroundColor: Colors.transparent,
        body: VideoBackground(
          assetPath: 'assets/images/background.mp4',
          overlayOpacity: .48,
          tintColor: AppTheme.tealDeep,
          tintOpacity: .34,
          cardMargin: const EdgeInsets.all(14),
          cardRadius: 32,
          child: SafeArea(
            child: Column(children: [
              Padding(
                padding: const EdgeInsets.fromLTRB(12, 8, 18, 8),
                child: Row(children: [
                  IconButton(
                    onPressed: () => Navigator.maybePop(context),
                    icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
                    style: IconButton.styleFrom(backgroundColor: const Color(0x33000000), minimumSize: const Size(44, 44)),
                  ),
                  const SizedBox(width: 10),
                  Expanded(child: Text('Share my location', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 18, fontWeight: FontWeight.w800))),
                  Icon(active ? Icons.location_on_rounded : Icons.location_off_outlined, color: active ? AppTheme.tealMint : Colors.white54),
                ]),
              ),
              Expanded(
                child: Center(
                  child: SizedBox(
                    width: ResponsiveShell.isWebPreview(context)
                        ? 780
                        : double.infinity,
                    child: _loading
                        ? const Center(
                            child: CircularProgressIndicator(
                              color: AppTheme.tealMint,
                            ),
                          )
                        : ListView(
                            padding: const EdgeInsets.fromLTRB(20, 14, 20, 28),
                            children: [
                          Container(
                            padding: const EdgeInsets.all(18),
                            decoration: BoxDecoration(
                              gradient: LinearGradient(colors: active ? const [Color(0xFF075C52), Color(0xFF063B3A)] : const [Color(0xFF064D4C), Color(0xFF062F32)]),
                              borderRadius: BorderRadius.circular(22),
                              border: Border.all(color: AppTheme.tealMint.withOpacity(.36)),
                            ),
                            child: Row(children: [
                              Container(width: 52, height: 52, decoration: BoxDecoration(color: AppTheme.tealMint.withOpacity(.14), borderRadius: BorderRadius.circular(17)), child: Icon(active ? Icons.location_on_rounded : Icons.location_off_rounded, color: AppTheme.tealMint, size: 27)),
                              const SizedBox(width: 13),
                              Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                                Text(active ? 'Location sharing is on' : 'Choose when to share', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w800)),
                                const SizedBox(height: 5),
                                Text(
                                  _alwaysOn
                                      ? 'Sharing stays on until you stop it. Keep this screen open to send location updates.'
                                      : !active && _duration == 0
                                          ? 'With Always selected, sharing will stay on until you stop it. Keep this screen open to send updates.'
                                          : 'Location updates are sent while this screen is open. The session ends at its selected time or when you stop it.',
                                  style: GoogleFonts.dmSans(
                                    color: const Color(0xFFB7D8D4),
                                    fontSize: 11.5,
                                    height: 1.4,
                                  ),
                                ),
                              ])),
                              if (active) Container(width: 9, height: 9, decoration: const BoxDecoration(color: AppTheme.tealMint, shape: BoxShape.circle)),
                            ]),
                          ),
                          const SizedBox(height: 16),
                          if (!active)
                            Container(
                              padding: const EdgeInsets.all(16),
                              decoration: BoxDecoration(color: const Color(0xD800292A), borderRadius: BorderRadius.circular(20), border: Border.all(color: Colors.white.withOpacity(.09))),
                              child: Column(children: [
                                Align(
                                  alignment: Alignment.centerLeft,
                                  child: Text(
                                    'Sharing duration',
                                    style: GoogleFonts.dmSans(
                                      color: const Color(0xFFB7D8D4),
                                      fontSize: 12,
                                      fontWeight: FontWeight.w700,
                                    ),
                                  ),
                                ),
                                const SizedBox(height: 8),
                                Container(
                                  height: 54,
                                  padding: const EdgeInsets.symmetric(horizontal: 14),
                                  decoration: BoxDecoration(
                                    color: Colors.white,
                                    borderRadius: BorderRadius.circular(16),
                                  ),
                                  child: Row(children: [
                                    const Icon(Icons.timer_outlined, color: Color(0xFF858B88)),
                                    const SizedBox(width: 12),
                                    Expanded(
                                      child: DropdownButtonHideUnderline(
                                        child: DropdownButton<int>(
                                          value: _duration,
                                          isExpanded: true,
                                          dropdownColor: Colors.white,
                                          iconEnabledColor: const Color(0xFF858B88),
                                          style: GoogleFonts.dmSans(
                                            color: const Color(0xFF303735),
                                            fontSize: 15,
                                          ),
                                          items: const [
                                            DropdownMenuItem(value: 60, child: Text('1 hour')),
                                            DropdownMenuItem(value: 480, child: Text('8 hours')),
                                            DropdownMenuItem(value: 1440, child: Text('24 hours')),
                                            DropdownMenuItem(value: 0, child: Text('Always (until stopped)')),
                                          ],
                                          onChanged: _saving
                                              ? null
                                              : (value) => setState(
                                                    () => _duration = value ?? 480,
                                                  ),
                                        ),
                                      ),
                                    ),
                                  ]),
                                ),
                                const SizedBox(height: 8),
                                SwitchListTile.adaptive(
                                  value: _historyEnabled,
                                  onChanged: _saving ? null : (value) => setState(() => _historyEnabled = value),
                                  activeColor: AppTheme.tealMint,
                                  contentPadding: EdgeInsets.zero,
                                  title: Text('Share route history', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w700)),
                                  subtitle: Text('Store this session’s location updates as route history.', style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 11)),
                                ),
                                Divider(color: Colors.white.withOpacity(.08)),
                                SwitchListTile.adaptive(
                                  value: _geofencingEnabled,
                                  onChanged: _saving ? null : (value) => setState(() => _geofencingEnabled = value),
                                  activeColor: AppTheme.tealMint,
                                  contentPadding: EdgeInsets.zero,
                                  title: Text('Arrival and departure alerts', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w700)),
                                  subtitle: Text('Allow alerts when you enter or leave a parent-set area.', style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 11)),
                                ),
                              ]),
                            ),
                          if (active)
                            Container(
                              padding: const EdgeInsets.all(16),
                              decoration: BoxDecoration(color: const Color(0xD800292A), borderRadius: BorderRadius.circular(20), border: Border.all(color: Colors.white.withOpacity(.09))),
                              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                                Text('You are in control', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800)),
                                const SizedBox(height: 6),
                                Text('You can stop sharing at any time. Your parent only sees your location during this active session.', style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 12, height: 1.45)),
                              ]),
                            ),
                          if (_message != null) ...[
                            const SizedBox(height: 14),
                            Container(padding: const EdgeInsets.all(13), decoration: BoxDecoration(color: const Color(0xFF063A38), borderRadius: BorderRadius.circular(14), border: Border.all(color: AppTheme.tealMint.withOpacity(.25))), child: Text(_message!, style: GoogleFonts.dmSans(color: AppTheme.tealMint, fontSize: 12, fontWeight: FontWeight.w600))),
                          ],
                          const SizedBox(height: 18),
                          FilledButton.icon(
                            style: FilledButton.styleFrom(backgroundColor: active ? const Color(0xFF9F2C2C) : AppTheme.teal, foregroundColor: Colors.white, minimumSize: const Size.fromHeight(54), shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16))),
                            onPressed: _saving ? null : (active ? _stopSharing : _startSharing),
                            icon: _saving ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white)) : Icon(active ? Icons.stop_circle_outlined : Icons.share_location_rounded),
                            label: Text(_saving ? 'Please wait…' : active ? 'Stop sharing location' : 'Start sharing location', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800)),
                          ),
                            ],
                          ),
                  ),
                ),
              ),
            ]),
          ),
        ),
      ),
    );
  }
}

extension _FirstOrNull<T> on Iterable<T> {
  T? get firstOrNull => isEmpty ? null : first;
}
