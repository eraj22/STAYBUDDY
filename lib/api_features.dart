part of 'api.dart';

// =============================================================================
// FEATURE API EXTENSION
// New endpoints for student discovery gaps, warden tools and
// parent features live here so api.dart stays manageable. These methods reuse
// the private helpers (_base, _authHeaders, _parse) of [Api].
// =============================================================================

extension FeatureApi on Api {
  // ---------------------------------------------------------------------------
  // Generic JSON helpers (public so screens can call simple endpoints directly)
  // ---------------------------------------------------------------------------

  Uri _featureUri(String path, [Map<String, dynamic>? query]) {
    final params = <String, String>{};
    query?.forEach((key, value) {
      if (value == null) return;
      final text = value is List ? value.join(',') : value.toString();
      if (text.isEmpty) return;
      params[key] = text;
    });
    return Uri.parse('$_base$path').replace(queryParameters: params.isEmpty ? null : params);
  }

  Future<dynamic> getJson(String path, {Map<String, dynamic>? query, String? label}) async {
    final response = await http
        .get(_featureUri(path, query), headers: await _authHeaders())
        .timeout(const Duration(seconds: 20));
    return _parse(response, label ?? 'GET $path');
  }

  Future<dynamic> postJson(String path, [Object? body, String? label]) async {
    final response = await http
        .post(_featureUri(path), headers: await _authHeaders(), body: jsonEncode(body ?? const {}))
        .timeout(const Duration(seconds: 30));
    return _parse(response, label ?? 'POST $path');
  }

  Future<dynamic> patchJson(String path, [Object? body, String? label]) async {
    final response = await http
        .patch(_featureUri(path), headers: await _authHeaders(), body: jsonEncode(body ?? const {}))
        .timeout(const Duration(seconds: 30));
    return _parse(response, label ?? 'PATCH $path');
  }

  Future<dynamic> putJson(String path, [Object? body, String? label]) async {
    final response = await http
        .put(_featureUri(path), headers: await _authHeaders(), body: jsonEncode(body ?? const {}))
        .timeout(const Duration(seconds: 30));
    return _parse(response, label ?? 'PUT $path');
  }

  Future<dynamic> deleteJson(String path, [String? label]) async {
    final response = await http
        .delete(_featureUri(path), headers: await _authHeaders())
        .timeout(const Duration(seconds: 30));
    return _parse(response, label ?? 'DELETE $path');
  }

  Future<Uint8List> getBytes(String path, {String? label}) async {
    final headers = await _authHeaders();
    headers.remove('Content-Type');
    final response = await http.get(_featureUri(path), headers: headers).timeout(const Duration(seconds: 60));
    if (response.statusCode < 200 || response.statusCode >= 300) {
      _parse(response, label ?? 'Download');
    }
    return response.bodyBytes;
  }

  /// Extracts a list from either a bare JSON array or `{key: [...]}`.
  List<Map<String, dynamic>> listOf(dynamic data, [String? key]) {
    dynamic raw = data;
    if (data is Map) {
      if (key != null && data[key] is List) {
        raw = data[key];
      } else {
        raw = data.values.firstWhere((v) => v is List, orElse: () => const []);
      }
    }
    if (raw is! List) return const [];
    return raw.whereType<Map>().map((e) => Map<String, dynamic>.from(e)).toList();
  }

  Map<String, dynamic> mapOf(dynamic data, [String? key]) {
    if (data is Map) {
      if (key != null && data[key] is Map) return Map<String, dynamic>.from(data[key] as Map);
      return Map<String, dynamic>.from(data);
    }
    return <String, dynamic>{};
  }

  // ---------------------------------------------------------------------------
  // STUDENT DISCOVERY (UC1-UC10)
  // ---------------------------------------------------------------------------

  /// Published hostel search (UC1-UC4, UC6).
  Future<List<Map<String, dynamic>>> searchHostels({
    double? latitude,
    double? longitude,
    double? radiusKm,
    String? city,
    String? university,
    String? hostelType,
    String? searchText,
    num? minPrice,
    num? maxPrice,
    String? roomType,
    List<String> amenities = const [],
    String? sort,
  }) async {
    final data = await getJson('/api/hostels/search', query: {
      'latitude': latitude,
      'longitude': longitude,
      if (latitude != null) 'radius_km': radiusKm ?? 5,
      'city': city,
      'university': university,
      'hostel_type': hostelType,
      'search_text': searchText,
      'min_price': minPrice,
      'max_price': maxPrice,
      'room_type': roomType,
      'amenities': amenities.isEmpty ? null : amenities,
      'sort': sort,
    });
    return listOf(data, 'hostels');
  }

  Future<Map<int, Map<String, dynamic>>> matchScores(List<int> hostelIds, {double? latitude, double? longitude}) async {
    final data = await postJson('/api/student/match-scores', {
      'hostel_ids': hostelIds,
      if (latitude != null) 'latitude': latitude,
      if (longitude != null) 'longitude': longitude,
    });
    final scores = <int, Map<String, dynamic>>{};
    for (final s in listOf(data, 'scores')) {
      final id = int.tryParse('${s['hostel_id']}');
      if (id != null) scores[id] = s;
    }
    return scores;
  }

  Future<void> logInteraction(int hostelId, String actionType) async {
    try {
      await postJson('/api/interactions', {'hostel_id': hostelId, 'action_type': actionType});
    } catch (_) {
      // Interaction logging must never block the student's flow.
    }
  }

  Future<Map<String, dynamic>> voiceSearch(String transcript) async => mapOf(await postJson('/api/voice/search', {'transcript': transcript}));

  Future<List<Map<String, dynamic>>> searchHistory() async => listOf(await getJson('/api/search-history'), 'searches');

  Future<void> saveSearchHistory(String? query, Map<String, dynamic> filters, int resultCount) async {
    try {
      await postJson('/api/search-history', {'query_text': query, 'filters': filters, 'result_count': resultCount});
    } catch (_) {}
  }

  Future<List<Map<String, dynamic>>> popularUniversities() async => listOf(await getJson('/api/universities/popular'), 'universities');

  Future<void> requestUniversity(String name, {String? city, String? note}) =>
      postJson('/api/student/university-requests', {'university_name': name, 'city': city, 'note': note});

  Future<List<Map<String, dynamic>>> availabilityAlerts() async => listOf(await getJson('/api/student/availability-alerts'), 'alerts');

  Future<void> createAvailabilityAlert({String? university, String? city, String? hostelType, num? maxPrice, double? latitude, double? longitude, double? radiusKm}) =>
      postJson('/api/student/availability-alerts', {
        'university': university,
        'city': city,
        'hostel_type': hostelType,
        'max_price': maxPrice,
        if (latitude != null) 'latitude': latitude,
        if (longitude != null) 'longitude': longitude,
        if (latitude != null) 'radius_km': radiusKm ?? 10,
      });

  Future<void> deleteAvailabilityAlert(int id) => deleteJson('/api/student/availability-alerts/$id');

  Future<List<Map<String, dynamic>>> compareHostels(List<int> ids) async => listOf(await getJson('/api/hostels/compare', query: {'ids': ids}));

  Future<List<Map<String, dynamic>>> similarHostels(int hostelId) async => listOf(await getJson('/api/hostels/$hostelId/similar'), 'hostels');

  Future<List<Map<String, dynamic>>> nearbyPlaces(int hostelId) async {
    try {
      return listOf(await getJson('/api/hostels/$hostelId/nearby-places'), 'places');
    } catch (_) {
      return const [];
    }
  }

  // Favourites (UC8)
  Future<void> updateFavouriteNote(int favoriteId, String? note) => patchJson('/api/favorites/$favoriteId', {'note': note});

  Future<List<Map<String, dynamic>>> favouriteLists() async => listOf(await getJson('/api/favorite-lists'), 'lists');

  Future<Map<String, dynamic>> createFavouriteList(String name) async => mapOf(await postJson('/api/favorite-lists', {'name': name}), 'list');

  Future<void> addToFavouriteList(int listId, int favoriteId) => postJson('/api/favorite-lists/$listId/items', {'favorite_id': favoriteId});

  Future<void> removeFromFavouriteList(int listId, int favoriteId) => deleteJson('/api/favorite-lists/$listId/items/$favoriteId');

  Future<Map<String, dynamic>> shareFavouriteList(int listId, {int durationDays = 7}) async =>
      mapOf(await postJson('/api/favorite-lists/$listId/shares', {'duration_days': durationDays}));

  Future<void> revokeFavouriteShare(String shareId) => postJson('/api/favorite-shares/$shareId/revoke');

  // Booking documents (UC11)
  Future<List<Map<String, dynamic>>> bookingDocumentRequirements(int hostelId) async {
    try {
      return listOf(await getJson('/api/hostels/$hostelId/booking-document-requirements'), 'requirements');
    } catch (_) {
      return const [];
    }
  }

  Future<List<Map<String, dynamic>>> bookingDocuments(int bookingId) async => listOf(await getJson('/api/bookings/$bookingId/documents'), 'documents');

  Future<void> uploadBookingDocument(int bookingId, {required String documentCode, required String filename, required String contentType, required String base64}) =>
      postJson('/api/bookings/$bookingId/documents', {'document_code': documentCode, 'filename': filename, 'content_type': contentType, 'content_base64': base64});

  Future<void> deleteBookingDocument(int bookingId, int documentId) => deleteJson('/api/bookings/$bookingId/documents/$documentId');

  // CNIC pictures (16.x): students and parents upload their own; the
  // hostel's owner and wardens can view the student's and linked parents'.
  Future<Map<String, dynamic>> myCnicDocument() async {
    final data = await getJson('/api/me/cnic-document');
    return data is Map && data['document'] is Map ? Map<String, dynamic>.from(data['document'] as Map) : <String, dynamic>{'uploaded': false};
  }

  Future<Uint8List> myCnicDocumentFile() => getBytes('/api/me/cnic-document/file', label: 'CNIC picture');

  Future<Map<String, dynamic>> uploadMyCnicDocument({required String filename, required String contentType, required String base64}) async {
    final data = await putJson('/api/me/cnic-document', {'filename': filename, 'content_type': contentType, 'content_base64': base64});
    return data is Map && data['document'] is Map ? Map<String, dynamic>.from(data['document'] as Map) : <String, dynamic>{'uploaded': true};
  }

  Future<Map<String, dynamic>> staffStudentCnicDocuments(int studentId) async =>
      Map<String, dynamic>.from(await getJson('/api/staff/students/$studentId/cnic-documents') as Map);

  Future<Uint8List> staffCnicDocumentFile(int studentId, int userId) =>
      getBytes('/api/staff/students/$studentId/cnic-documents/$userId/file', label: 'CNIC picture');

  // Complaints (UC12)
  Future<Map<String, dynamic>> complaintThread(int complaintId) async => mapOf(await getJson('/api/complaints/$complaintId/thread'));

  Future<void> addComplaintComment(int complaintId, String message, {bool clarification = false}) =>
      postJson('/api/complaints/$complaintId/comments', {'message': message, if (clarification) 'kind': 'clarification_request'});

  Future<void> acceptComplaintResolution(int complaintId) => postJson('/api/complaints/$complaintId/accept');

  Future<void> reopenComplaint(int complaintId, String reason) => postJson('/api/complaints/$complaintId/reopen', {'reason': reason});

  Future<void> complaintFeedback(int complaintId, int rating, {String? comment}) =>
      postJson('/api/complaints/$complaintId/feedback', {'rating': rating, if (comment != null && comment.isNotEmpty) 'comment': comment});

  Future<void> escalateComplaint(int complaintId, String reason) => postJson('/api/complaints/$complaintId/escalate', {'reason': reason});

  Future<List<Map<String, dynamic>>> complaintEvidence(int complaintId) async => listOf(await getJson('/api/complaints/$complaintId/evidence'), 'evidence');

  Future<Uint8List> downloadComplaintEvidence(int evidenceId) => getBytes('/api/complaint-evidence/$evidenceId/download');

  Future<void> uploadComplaintEvidence(int complaintId, {required String filename, required String contentType, required String base64}) =>
      postJson('/api/complaints/$complaintId/evidence', {'filename': filename, 'content_type': contentType, 'content_base64': base64});

  // Emergencies (UC14, warden, P-11)
  Future<List<Map<String, dynamic>>> emergencies() async => listOf(await getJson('/api/emergencies'), 'incidents');

  Future<Map<String, dynamic>> emergencyTimeline(int id) async => mapOf(await getJson('/api/emergencies/$id/timeline'));

  Future<void> cancelEmergency(int id, String reason) => postJson('/api/emergencies/$id/cancel', {'reason': reason});

  Future<void> updateEmergency(int id, String status, {String? reason}) => patchJson('/api/emergencies/$id', {'status': status, if (reason != null) 'reason': reason});

  Future<void> addEmergencyNote(int id, String note) => postJson('/api/emergencies/$id/notes', {'note': note});
  // ---------------------------------------------------------------------------
  // WARDEN (W-1, W-2, emergencies, empty beds)
  // ---------------------------------------------------------------------------

  /// POST with an Idempotency-Key header (required by escalate / related links).
  Future<dynamic> postJsonKeyed(String path, Object body, {String? key}) async {
    final headers = {...await _authHeaders(), 'Idempotency-Key': key ?? 'flutter-${DateTime.now().microsecondsSinceEpoch}'};
    final response = await http.post(_featureUri(path), headers: headers, body: jsonEncode(body)).timeout(const Duration(seconds: 30));
    return _parse(response, 'POST $path');
  }

  Future<int?> wardenHostelId() async {
    final data = mapOf(await getJson('/api/warden/assigned-hostel'), 'hostel');
    return int.tryParse('${data['id']}');
  }

  Future<Map<String, dynamic>> wardenComplaintMetrics() async => mapOf(await getJson('/api/warden/complaints/metrics'));

  Future<void> wardenSetComplaintStatus(int id, String status, {String? summary, String? actions, String? prevention}) =>
      updateWardenComplaint(complaintId: id, status: status, safeResolutionSummary: summary, actionsTaken: actions, preventionFollowUpNotes: prevention);

  Future<void> wardenMarkInvalid(int id, {required String kind, required String reason, int? duplicateOf}) =>
      postJson('/api/warden/complaints/$id/mark-invalid', {'kind': kind, 'reason': reason, if (duplicateOf != null) 'duplicate_of': duplicateOf});

  Future<void> wardenAddInvestigation(int id, {required String findings, String? rootCause, String? immediateActions, String? preventiveMeasures}) =>
      postJson('/api/warden/complaints/$id/investigations', {
        'findings': findings,
        'root_cause': rootCause,
        'immediate_actions': immediateActions,
        'preventive_measures': preventiveMeasures,
      });

  Future<void> wardenEscalateComplaint(int id, {required String reason, String urgency = 'high'}) =>
      postJsonKeyed('/api/warden/complaints/$id/escalate', {'reason': reason, 'urgency': urgency}, key: 'escalate-$id');

  Future<void> wardenLinkRelated(int sourceId, int primaryId, String reason) =>
      postJsonKeyed('/api/warden/complaints/$sourceId/related', {'primary_complaint_id': primaryId, 'reason': reason}, key: 'related-$sourceId-$primaryId');

  Future<List<Map<String, dynamic>>> complaintRelated(int id) async => listOf(await getJson('/api/complaints/$id/related'), 'related_links');

  Future<void> wardenResolveGroup(int primaryId, {required String summary, required String actions}) =>
      postJson('/api/warden/complaints/$primaryId/resolve-group', {'safe_resolution_summary': summary, 'actions_taken': actions});

  Future<Map<String, dynamic>> curfewCompliance({String? date}) async => mapOf(await getJson('/api/warden/curfew-compliance', query: {'date': date}));

  Future<Map<String, dynamic>> evaluateCurfew(int hostelId) async => mapOf(await postJson('/api/warden/attendance/evaluate-curfew', {'hostel_id': hostelId}));

  Future<Map<String, dynamic>> attendancePatterns({int days = 14}) async => mapOf(await getJson('/api/warden/attendance/patterns', query: {'days': days}));

  Future<List<Map<String, dynamic>>> attendanceEventLog({int days = 3, int? studentId}) async =>
      listOf(await getJson('/api/warden/attendance/event-log', query: {'days': days, 'student_id': studentId}), 'events');

  Future<void> correctAttendanceEvent(int eventId, {required String direction, required DateTime occurredAt, required String reason}) =>
      postJson('/api/warden/attendance/events/$eventId/corrections', {'direction': direction, 'occurred_at': occurredAt.toUtc().toIso8601String(), 'reason': reason});
  // ---------------------------------------------------------------------------
  // PARENT (P-1 .. P-11)
  // ---------------------------------------------------------------------------

  Future<void> selectParentChild(int studentId) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(parentSelectedChildKey, '$studentId');
  }

  /// Linked children (selected child first) as typed maps.
  Future<List<Map<String, dynamic>>> parentChildren() async =>
      (await getParentChildren()).whereType<Map>().map((e) => Map<String, dynamic>.from(e)).toList();

  Future<Map<String, dynamic>> parentChildHostel(int studentId) async => mapOf(await getJson('/api/parent/children/$studentId/hostel'));

  Future<Map<String, dynamic>> parentAttendancePattern(int studentId, {String period = 'week'}) async =>
      mapOf(await getJson('/api/parent/children/$studentId/attendance-pattern', query: {'period': period}));

  Future<List<Map<String, dynamic>>> parentFeeReminders() async => listOf(await getJson('/api/parent/fee-reminders'), 'reminders');

  Future<Map<String, dynamic>> parentFeeStatement(int studentId) async => mapOf(await getJson('/api/parent/children/$studentId/fee-statements'));

  Future<Map<String, dynamic>> notificationPreferences() async => mapOf(await getJson('/api/notification-preferences'));

  Future<void> saveNotificationPreferences(Map<String, bool> values) => putJson('/api/notification-preferences', values);

  Future<List<Map<String, dynamic>>> parentMeetings() async => listOf(await getJson('/api/parent/meeting-requests'), 'meetings');

  Future<void> requestParentMeeting(int studentId, {required int hostelId, int? staffId, required DateTime scheduledFor, required int durationMinutes, required String mode, required String topic, String? details}) =>
      postJson('/api/parent/children/$studentId/meeting-requests', {
        'hostel_id': hostelId,
        if (staffId != null) 'requested_staff_user_id': staffId,
        'scheduled_for': scheduledFor.toUtc().toIso8601String(),
        'duration_minutes': durationMinutes,
        'mode': mode,
        'topic': topic,
        if (details != null && details.isNotEmpty) 'details': details,
      });

  Future<void> cancelParentMeeting(int id) => postJson('/api/parent/meeting-requests/$id/cancel');

  Future<List<Map<String, dynamic>>> geofences(int studentId) async => listOf(await getJson('/api/parent/children/$studentId/geofences'), 'geofences');

  Future<void> createGeofence(int studentId, {required String name, required double latitude, required double longitude, required int radiusM}) =>
      postJson('/api/parent/children/$studentId/geofences', {'name': name, 'latitude': latitude, 'longitude': longitude, 'radius_m': radiusM});

  Future<void> updateGeofence(int studentId, int id, {String? name, double? latitude, double? longitude, int? radiusM}) =>
      patchJson('/api/parent/children/$studentId/geofences/$id', {
        if (name != null) 'name': name,
        if (latitude != null) 'latitude': latitude,
        if (longitude != null) 'longitude': longitude,
        if (radiusM != null) 'radius_m': radiusM,
      });

  Future<void> deleteGeofence(int studentId, int id) => deleteJson('/api/parent/children/$studentId/geofences/$id');

  Future<List<Map<String, dynamic>>> geofenceEvents(int studentId) async => listOf(await getJson('/api/parent/children/$studentId/geofence-events'), 'events');

  Future<List<Map<String, dynamic>>> locationHistory(int studentId) async => listOf(await getJson('/api/parent/children/$studentId/location/history'), 'locations');

  Future<List<Map<String, dynamic>>> parentTransport(int studentId) async => listOf(await getJson('/api/parent/children/$studentId/transport'), 'assignments');

  Future<List<Map<String, dynamic>>> studentTransport() async => listOf(await getJson('/api/student/transport'), 'assignments');

  Future<void> acknowledgeAnnouncement(int announcementId, int studentId) =>
      postJson('/api/parent/announcements/$announcementId/acknowledge', {'student_id': studentId});
}
