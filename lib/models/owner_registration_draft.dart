import 'dart:async';
import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'owner_room_setup_draft.dart';
import 'owner_attendance_boundary_draft.dart';
import 'owner_draft_media.dart' as media;

/// Local, account-scoped drafts. Only a successful registration clears them.
class OwnerRegistrationDraft {
  static late SharedPreferences preferences;
  static final Set<String> _completed = {};
  static final Map<String, String> _latest = {};
  static Future<void> _writes = Future.value();
  static final ValueNotifier<String?> saveError = ValueNotifier(null);
  static Future<void> flush() => _writes;
  static void restoreAttendanceBoundary(String email) {
    OwnerAttendanceBoundaryDraft.clear();
    final draft = read(email);
    final savedMap = draft['OwnerHostelMapScreen'];
    final fields = savedMap is Map ? savedMap['fields'] : null;
    final mapPoints = fields is Map ? fields['boundary'] : null;
    final rootPoints = draft['boundary'];
    for (final source in [mapPoints, rootPoints]) {
      if (source is! List || source.length < 3 || source.length > 30) continue;
      try {
        final points = source
            .map(
              (point) => <String, double>{
                'latitude':
                    ((point is Map ? point['latitude'] : point[0]) as num)
                        .toDouble(),
                'longitude':
                    ((point is Map ? point['longitude'] : point[1]) as num)
                        .toDouble(),
              },
            )
            .toList();
        if (points.any(
          (p) =>
              !p['latitude']!.isFinite ||
              !p['longitude']!.isFinite ||
              p['latitude']!.abs() > 90 ||
              p['longitude']!.abs() > 180,
        ))
          continue;
        OwnerAttendanceBoundaryDraft.replace(points);
        return;
      } catch (_) {
        continue;
      }
    }
  }

  static Future<void> initialize() async {
    preferences = await SharedPreferences.getInstance();
    _latest.clear();
  }

  static String key(String email) =>
      'owner_registration_v1_${email.trim().toLowerCase()}';
  static Map<String, dynamic> read(String email) {
    try {
      return Map<String, dynamic>.from(
        jsonDecode(
              _latest[key(email)] ?? preferences.getString(key(email)) ?? '{}',
            )
            as Map,
      );
    } catch (_) {
      return {};
    }
  }

  static void save(
    String email,
    String step,
    Map<String, dynamic> args,
    Map<String, dynamic> fields,
  ) {
    if (_completed.contains(key(email))) return;
    final draft = read(email);
    draft[step] = {'args': args, 'fields': fields};
    draft['current'] = step;
    draft['roomPlan'] = OwnerRoomSetupDraft.rooms;
    draft['boundary'] = OwnerAttendanceBoundaryDraft.points;
    final encoded = jsonEncode(draft);
    if ((_latest[key(email)] ?? preferences.getString(key(email))) != encoded) {
      _latest[key(email)] = encoded;
      _writes = _writes.then((_) async {
        if (_completed.contains(key(email))) return;
        try {
          if (!await preferences.setString(key(email), encoded))
            throw StateError('Storage rejected draft');
          saveError.value = null;
        } catch (_) {
          saveError.value =
              'Your registration draft could not be saved on this device. Keep this screen open and check available storage.';
        }
      });
    }
  }

  static Future<void> clear(String email) async {
    _completed.add(key(email));
    await flush();
    _latest.remove(key(email));
    await preferences.remove(key(email));
    for (final field in [
      '_exteriorImage',
      '_roomImage',
      '_commonImage',
      '_walkthroughVideo',
    ]) {
      try {
        await media.removeDraftMedia('${key(email)}_$field');
      } catch (_) {}
    }
  }

  static void begin(String email) => _completed.remove(key(email));
}

/// Captures edits, including text changes that don't rebuild their parent.
mixin OwnerDraftState<T extends StatefulWidget> on State<T> {
  bool get draftEnabled => true;
  String get draftEmail;
  String get draftStep;
  Map<String, dynamic> draftArguments();
  Map<String, dynamic> draftFields();
  void restoreDraftFields(Map<String, dynamic> fields);
  void resumeDraft() {}
  Timer? _draftTimer;
  bool _draftReady = false;
  void _showDraftError() {
    if (!mounted || ModalRoute.of(context)?.isCurrent != true) return;
    final error = OwnerRegistrationDraft.saveError.value;
    if (error != null)
      ScaffoldMessenger.maybeOf(
        context,
      )?.showSnackBar(SnackBar(content: Text(error)));
  }

  @override
  void initState() {
    super.initState();
    OwnerRegistrationDraft.saveError.addListener(_showDraftError);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || !draftEnabled) return;
      final record = OwnerRegistrationDraft.read(draftEmail)[draftStep];
      if (record is Map && record['fields'] is Map) {
        setState(
          () => restoreDraftFields(Map<String, dynamic>.from(record['fields'])),
        );
      }
      resumeDraft();
      _draftReady = true;
      saveDraftNow();
      _draftTimer = Timer.periodic(
        const Duration(milliseconds: 250),
        (_) => saveDraftNow(),
      );
    });
  }

  void saveDraftNow() {
    if (!_draftReady || !mounted || ModalRoute.of(context)?.isCurrent != true)
      return;
    try {
      OwnerRegistrationDraft.save(
        draftEmail,
        draftStep,
        draftArguments(),
        draftFields(),
      );
    } catch (error) {
      debugPrint('Registration draft snapshot failed: $error');
      OwnerRegistrationDraft.saveError.value =
          'Draft saving needs an app restart. Please hot restart the app to continue saving your progress.';
    }
  }

  @override
  void setState(VoidCallback fn) {
    super.setState(fn);
    if (_draftReady) saveDraftNow();
  }

  @override
  void dispose() {
    _draftTimer?.cancel();
    OwnerRegistrationDraft.saveError.removeListener(_showDraftError);
    super.dispose();
  }
}
