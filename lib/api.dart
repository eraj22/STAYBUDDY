import 'services/live_location_sender.dart';
import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http_raw;
import 'package:shared_preferences/shared_preferences.dart';

import 'config.dart';

part 'api_features.dart';

/// Thin wrapper over package:http used by every API call in this file. When the
/// server cannot be reached (no internet, backend down) it throws a clear
/// message instead of a raw "ClientException: Failed to fetch, uri=..." text,
/// because screens show the error message to the user as-is.
class _FriendlyHttp {
  const _FriendlyHttp();

  static const offlineMessage =
      'Cannot reach StayBuddy right now. Check your internet connection and try again.';

  Future<http_raw.Response> _guard(Future<http_raw.Response> Function() call) async {
    try {
      return await call();
    } on http_raw.ClientException {
      throw Exception(offlineMessage);
    }
  }

  Future<http_raw.Response> get(Uri url, {Map<String, String>? headers}) =>
      _guard(() => http_raw.get(url, headers: headers));
  Future<http_raw.Response> post(Uri url, {Map<String, String>? headers, Object? body, Encoding? encoding}) =>
      _guard(() => http_raw.post(url, headers: headers, body: body, encoding: encoding));
  Future<http_raw.Response> put(Uri url, {Map<String, String>? headers, Object? body, Encoding? encoding}) =>
      _guard(() => http_raw.put(url, headers: headers, body: body, encoding: encoding));
  Future<http_raw.Response> patch(Uri url, {Map<String, String>? headers, Object? body, Encoding? encoding}) =>
      _guard(() => http_raw.patch(url, headers: headers, body: body, encoding: encoding));
  Future<http_raw.Response> delete(Uri url, {Map<String, String>? headers, Object? body, Encoding? encoding}) =>
      _guard(() => http_raw.delete(url, headers: headers, body: body, encoding: encoding));
}

const http = _FriendlyHttp();

// =============================================================================
// AUTH STORAGE
// =============================================================================

/// SharedPreferences key holding the parent's currently selected child id.
const parentSelectedChildKey = 'parent_selected_child_id';

class AuthStore {
  static const _tokenKey = 'auth_token';
  static const _userKey = 'auth_user';

  static Future<void> saveToken(String token) async {
    final prefs = await SharedPreferences.getInstance();

    await prefs.setString(_tokenKey, token);
  }

  static Future<String?> getToken() async {
    final prefs = await SharedPreferences.getInstance();

    return prefs.getString(_tokenKey);
  }

  static Future<void> saveUser(Map<String, dynamic> user) async {
    final prefs = await SharedPreferences.getInstance();

    await prefs.setString(_userKey, jsonEncode(user));
  }

  static Future<Map<String, dynamic>?> getUser() async {
    final prefs = await SharedPreferences.getInstance();

    final raw = prefs.getString(_userKey);

    if (raw == null) {
      return null;
    }

    return Map<String, dynamic>.from(jsonDecode(raw) as Map);
  }

  static Future<void> clear() async {
    final prefs = await SharedPreferences.getInstance();

    await prefs.remove(_tokenKey);

    await prefs.remove(_userKey);
  }

  static Future<bool> isLoggedIn() async {
    final token = await getToken();

    return token != null && token.isNotEmpty;
  }

  static Future<String?> getRole() async {
    final user = await getUser();

    return user?['role']?.toString();
  }
}

// =============================================================================
// API
// =============================================================================

class Api {
  final String _base = AppConfig.baseUrl;

  Future<Map<String, String>> _authHeaders() async {
    final token = await AuthStore.getToken();

    return {
      'Content-Type': 'application/json',
      if (token != null && token.isNotEmpty) 'Authorization': 'Bearer $token',
    };
  }

  // ===========================================================================
  // AI ASSISTANT
  // ===========================================================================

  Future<List<dynamic>> getChatSessions({String? query, int offset = 0}) async {
    final uri = Uri.parse('$_base/api/chat/sessions').replace(
      queryParameters: {
        if (query != null && query.trim().isNotEmpty) 'q': query.trim(),
        'offset': offset.toString(),
      },
    );
    final response = await http.get(uri, headers: await _authHeaders());
    final data = Map<String, dynamic>.from(
      _parse(response, 'Get chats') as Map,
    );
    return List<dynamic>.from(data['sessions'] as List? ?? const []);
  }

  Future<Map<String, dynamic>> createChatSession({String? title}) async {
    final response = await http.post(
      Uri.parse('$_base/api/chat/sessions'),
      headers: await _authHeaders(),
      body: jsonEncode({if (title != null) 'title': title}),
    );
    return Map<String, dynamic>.from(_parse(response, 'Create chat') as Map);
  }

  Future<List<dynamic>> getChatMessages(String sessionId) async {
    final response = await http.get(
      Uri.parse('$_base/api/chat/sessions/$sessionId/messages'),
      headers: await _authHeaders(),
    );
    final data = Map<String, dynamic>.from(
      _parse(response, 'Get messages') as Map,
    );
    return List<dynamic>.from(data['messages'] as List? ?? const []);
  }

  Future<Map<String, dynamic>> renameChatSession(
    String sessionId,
    String title,
  ) async {
    final response = await http.patch(
      Uri.parse('$_base/api/chat/sessions/$sessionId'),
      headers: await _authHeaders(),
      body: jsonEncode({'title': title.trim()}),
    );
    return Map<String, dynamic>.from(_parse(response, 'Rename chat') as Map);
  }

  Future<void> deleteChatSession(String sessionId) async {
    final response = await http.delete(
      Uri.parse('$_base/api/chat/sessions/$sessionId'),
      headers: await _authHeaders(),
    );
    _parse(response, 'Delete chat');
  }

  Future<Map<String, dynamic>> sendChatMessage({
    required String sessionId,
    required String message,
    String provider = 'groq',
    String? requestId,
    String? language,
    http_raw.Client? client,
  }) async {
    final requester = client ?? http_raw.Client();
    try {
      final response = await requester.post(
        Uri.parse('$_base/api/chat/sessions/$sessionId/messages'),
        headers: await _authHeaders(),
        body: jsonEncode({
          'message': message.trim(),
          'provider': provider,
          if (language != null) 'language': language,
          'request_id':
              requestId ?? DateTime.now().microsecondsSinceEpoch.toString(),
        }),
      );
      return Map<String, dynamic>.from(_parse(response, 'Send message') as Map);
    } finally {
      if (client == null) requester.close();
    }
  }

  Future<Map<String, dynamic>> submitChatFeedback(
    int messageId, {
    required bool helpful,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/chat/messages/$messageId/feedback'),
      headers: await _authHeaders(),
      body: jsonEncode({'helpful': helpful}),
    );
    return Map<String, dynamic>.from(_parse(response, 'Save feedback') as Map);
  }

  Future<Map<String, dynamic>> executeAssistantAction(
    Map<String, dynamic> action,
  ) async {
    final path = action['path']?.toString();
    final method = action['method']?.toString().toUpperCase() ?? 'POST';
    if (path == null || !path.startsWith('/api/')) {
      throw Exception('This assistant action is not valid.');
    }
    final body = action['body'] is Map
        ? Map<String, dynamic>.from(action['body'] as Map)
        : <String, dynamic>{};
    final headers = {...await _authHeaders()};
    // Actions that create records (complaint, SOS) carry a one-time key so a
    // double tap or retry never creates a duplicate.
    final idempotencyKey = action['idempotency_key']?.toString();
    if (idempotencyKey != null && idempotencyKey.isNotEmpty) headers['Idempotency-Key'] = idempotencyKey;
    final uri = Uri.parse('$_base$path');
    late final http_raw.Response response;
    switch (method) {
      case 'PATCH':
        response = await http.patch(
          uri,
          headers: headers,
          body: jsonEncode(body),
        );
        break;
      case 'PUT':
        response = await http.put(
          uri,
          headers: headers,
          body: jsonEncode(body),
        );
        break;
      case 'DELETE':
        response = await http.delete(
          uri,
          headers: headers,
          body: jsonEncode(body),
        );
        break;
      default:
        response = await http.post(
          uri,
          headers: headers,
          body: jsonEncode(body),
        );
    }
    final value = _parse(response, 'Assistant action');
    return value is Map
        ? Map<String, dynamic>.from(value)
        : <String, dynamic>{};
  }

  dynamic _parse(http_raw.Response response, String label) {
    final body = response.body.trim();

    if (body.isEmpty) {
      if (response.statusCode >= 200 && response.statusCode < 300) {
        return <String, dynamic>{};
      }

      throw Exception(
        'Something went wrong (error ${response.statusCode}). Please try again.',
      );
    }

    if (body.startsWith('<') || body.startsWith('<!')) {
      throw Exception(
        'StayBuddy is not responding correctly (error ${response.statusCode}). Please try again later.',
      );
    }

    if (response.statusCode >= 200 && response.statusCode < 300) {
      return jsonDecode(body);
    }

    try {
      final parsed = jsonDecode(body);

      // Server error messages are written for users; show them without the
      // internal request label and status code.
      if (parsed is Map) {
        throw Exception('${parsed['error'] ?? parsed['message'] ?? 'Something went wrong (error ${response.statusCode}).'}');
      }

      throw Exception('Something went wrong (error ${response.statusCode}). Please try again.');
    } catch (error) {
      if (error is Exception) {
        rethrow;
      }

      throw Exception('Something went wrong (error ${response.statusCode}). Please try again.');
    }
  }

  // ===========================================================================
  // AUTH
  // ===========================================================================

  /// Set by the splash screen when the app reopens with a saved session: the
  /// next [login] call checks the saved token instead of sending a password,
  /// so each role's login screen can reuse its normal post-login routing.
  static bool resumeSavedSession = false;

  /// Returns `{token, user}` when the saved session is still valid, else null.
  Future<Map<String, dynamic>?> restoreSession() async {
    final token = await AuthStore.getToken();
    if (token == null || token.isEmpty) return null;
    try {
      final me = await getMe().timeout(const Duration(seconds: 10));
      final user = me['user'] is Map ? Map<String, dynamic>.from(me['user'] as Map) : me;
      if (user['role'] == null) return null;
      await AuthStore.saveUser(user);
      return {'token': token, 'user': user};
    } catch (_) {
      return null;
    }
  }

  Future<Map<String, dynamic>> login(String email, String password) async {
    if (resumeSavedSession) {
      resumeSavedSession = false;
      final restored = await restoreSession();
      if (restored != null) return restored;
      await AuthStore.clear();
      throw Exception('Your session has expired. Please log in again.');
    }
    final response = await http
        .post(
          Uri.parse('$_base/api/auth/login'),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({
            'email': email.trim().toLowerCase(),
            'password': password,
          }),
        )
        .timeout(const Duration(seconds: 10));

    final data = Map<String, dynamic>.from(_parse(response, 'Login') as Map);

    final token = data['token']?.toString();

    final userRaw = data['user'];

    if (token != null && token.isNotEmpty) {
      await AuthStore.saveToken(token);
    }

    if (userRaw is Map) {
      await AuthStore.saveUser(Map<String, dynamic>.from(userRaw));
    }

    return data;
  }

  Future<Map<String, dynamic>> register(
    String name,
    String email,
    String password, {
    String role = 'student',
    String? gender,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/auth/register'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'name': name.trim(),
        'email': email.trim().toLowerCase(),
        'password': password,
        'role': role,
        if (gender != null) 'gender': gender,
      }),
    );

    final data = Map<String, dynamic>.from(_parse(response, 'Register') as Map);

    final token = data['token']?.toString();

    final userRaw = data['user'];

    if (token != null && token.isNotEmpty) {
      await AuthStore.saveToken(token);
    }

    if (userRaw is Map) {
      await AuthStore.saveUser(Map<String, dynamic>.from(userRaw));
    }

    return data;
  }

  Future<Map<String, dynamic>> confirmPasswordReset(String code, String password) async {
    final response = await http.post(
      Uri.parse('$_base/api/auth/password-reset/confirm'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({'token': code.trim(), 'password': password}),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'ConfirmPasswordReset') as Map,
    );
  }

  Future<Map<String, dynamic>> changePassword(String current, String next) async {
    final response = await http.post(
      Uri.parse('$_base/api/auth/change-password'),
      headers: await _authHeaders(),
      body: jsonEncode({'current_password': current, 'new_password': next}),
    );
    return Map<String, dynamic>.from(_parse(response, 'ChangePassword') as Map);
  }

  Future<Map<String, dynamic>> requestPasswordReset(String email) async {
    final response = await http.post(
      Uri.parse('$_base/api/auth/password-reset/request'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({'email': email.trim().toLowerCase()}),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'RequestPasswordReset') as Map,
    );
  }

  // Do NOT use public register endpoint for Owner creation.
  Future<Map<String, dynamic>> getMe() async {
    final response = await http.get(
      Uri.parse('$_base/api/auth/me'),
      headers: await _authHeaders(),
    );

    return Map<String, dynamic>.from(_parse(response, 'GetMe') as Map);
  }

  /// Returns only confirmed, room-assigned hostel memberships for the
  /// signed-in student. Empty assignments means discovery-only access.
  Future<Map<String, dynamic>> getStudentAccess() async {
    final response = await http.get(
      Uri.parse('$_base/api/student/access'),
      headers: await _authHeaders(),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'GetStudentAccess') as Map,
    );
  }

  Future<Map<String, dynamic>> getStudentProfile() async {
    final response = await http.get(
      Uri.parse('$_base/api/student/profile'),
      headers: await _authHeaders(),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'GetStudentProfile') as Map,
    );
  }

  Future<Map<String, dynamic>> getStudentMealTimetable() async {
    final response = await http.get(Uri.parse('$_base/api/student/meal-timetable'), headers: await _authHeaders());
    return Map<String, dynamic>.from(_parse(response, 'GetStudentMealTimetable') as Map);
  }

  Future<Map<String, dynamic>> updateStudentProfile(
    Map<String, dynamic> values,
  ) async {
    final response = await http.put(
      Uri.parse('$_base/api/student/profile'),
      headers: await _authHeaders(),
      body: jsonEncode(values),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'UpdateStudentProfile') as Map,
    );
  }

  Future<Map<String, dynamic>> getBedAvailability(int hostelId) async {
    final response = await http.get(
      Uri.parse('$_base/api/student/hostels/$hostelId/bed-availability'),
      headers: {
        ...await _authHeaders(),
        'Cache-Control': 'no-cache',
      },
    );
    return Map<String, dynamic>.from(
      _parse(response, 'GetBedAvailability') as Map,
    );
  }

  Future<Map<String, dynamic>> createRoomChangeRequest({
    required int hostelId,
    required String reason,
    required int requestedRoomId,
    required String requestedBedNumber,
    int? requestedRoommateUserId,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/student/hostels/$hostelId/room-change-requests'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'reason': reason.trim(),
        'requested_room_id': requestedRoomId,
        'requested_bed_number': requestedBedNumber.trim(),
        if (requestedRoommateUserId != null)
          'requested_roommate_user_id': requestedRoommateUserId,
      }),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'CreateRoomChangeRequest') as Map,
    );
  }

  Future<Map<String, dynamic>> updateRoomChangeRequest({
    required int hostelId,
    required int requestId,
    required String reason,
    required int requestedRoomId,
    required String requestedBedNumber,
  }) async {
    final response = await http.patch(
      Uri.parse('$_base/api/student/hostels/$hostelId/room-change-requests/$requestId'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'reason': reason.trim(),
        'requested_room_id': requestedRoomId,
        'requested_bed_number': requestedBedNumber.trim(),
      }),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'UpdateRoomChangeRequest') as Map,
    );
  }

  Future<List<dynamic>> getStudentRoomChangeRequests() async {
    final response = await http.get(
      Uri.parse('$_base/api/student/room-change-requests'),
      headers: await _authHeaders(),
    );
    final data = Map<String, dynamic>.from(
      _parse(response, 'GetStudentRoomChangeRequests') as Map,
    );
    return List<dynamic>.from(data['requests'] as List? ?? const []);
  }

  Future<Map<String, dynamic>> submitHostelFeedback({
    required int hostelId,
    required String type,
    required int rating,
    String? comment,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/student/hostels/$hostelId/feedback'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'type': type,
        'rating': rating,
        'comment': comment?.trim() ?? '',
      }),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'SubmitHostelFeedback') as Map,
    );
  }

  Future<Map<String, dynamic>> getRoomPreferences(int hostelId) async {
    final response = await http.get(
      Uri.parse('$_base/api/student/hostels/$hostelId/preferences'),
      headers: await _authHeaders(),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'GetRoomPreferences') as Map,
    );
  }

  Future<Map<String, dynamic>> saveRoomPreferences({
    required int hostelId,
    String? culture,
    String? university,
    bool? shareProfile,
    String? sleepSchedule,
    String? dailySchedule,
    String? cleanliness,
    String? foodPreference,
    String? studyHabits,
    String? smokingPreference,
    String? guestPolicy,
    String? noisePreference,
    String? description,
    String? degreeProgram,
    int? semester,
  }) async {
    final response = await http.put(
      Uri.parse('$_base/api/student/hostels/$hostelId/preferences'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'culture_preference': culture?.trim() ?? '',
        'university_preference': university?.trim() ?? '',
        'sleep_schedule': sleepSchedule ?? '',
        'daily_schedule': dailySchedule ?? '',
        'cleanliness': cleanliness ?? '',
        'food_preference': foodPreference ?? '',
        'study_habits': studyHabits ?? '',
        'smoking_preference': smokingPreference ?? '',
        'guest_policy': guestPolicy ?? '',
        'noise_preference': noisePreference ?? '',
        'roommate_description': description?.trim() ?? '',
        'degree_program': degreeProgram?.trim() ?? '',
        if (semester != null) 'semester': semester,
        if (shareProfile != null) 'share_profile': shareProfile,
      }),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'SaveRoomPreferences') as Map,
    );
  }

  Future<Map<String, dynamic>> getStudentRoommateMatches(int hostelId) async {
    final response = await http.post(
      Uri.parse('$_base/api/roommate-matches'),
      headers: await _authHeaders(),
      body: jsonEncode({'hostel_id': hostelId}),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'GetStudentRoommateMatches') as Map,
    );
  }

  Future<Map<String, dynamic>> getHostelChat({
    required int hostelId,
    required String channel,
  }) async {
    final response = await http.get(
      Uri.parse('$_base/api/student/hostels/$hostelId/chat/$channel'),
      headers: await _authHeaders(),
    );
    return Map<String, dynamic>.from(_parse(response, 'GetHostelChat') as Map);
  }

  Future<Map<String, dynamic>> sendHostelChat({
    required int hostelId,
    required String channel,
    required String body,
    String? audioData,
    String? audioMime,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/student/hostels/$hostelId/chat/$channel'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'body': body.trim(),
        if (audioData != null) 'audio_data': audioData,
        if (audioMime != null) 'audio_mime': audioMime,
      }),
    );
    return Map<String, dynamic>.from(_parse(response, 'SendHostelChat') as Map);
  }

  Future<Map<String, dynamic>> uploadConversationMessageAttachment({
    required int messageId,
    required String fileName,
    required String contentType,
    required Uint8List bytes,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/conversation-messages/$messageId/attachments'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'filename': fileName,
        'content_type': contentType,
        'content_base64': base64Encode(bytes),
      }),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'Upload chat attachment') as Map,
    );
  }

  Future<Map<String, dynamic>> uploadHostelChatMessageAttachment({
    required int messageId,
    required String fileName,
    required String contentType,
    required Uint8List bytes,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/student/hostel-chat-messages/$messageId/attachments'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'filename': fileName,
        'content_type': contentType,
        'content_base64': base64Encode(bytes),
      }),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'Upload roommate chat attachment') as Map,
    );
  }

  Future<Uint8List> downloadMessageAttachment(
    int attachmentId, {
    bool hostelChat = false,
  }) async {
    final path = hostelChat
        ? '/api/hostel-message-attachments/$attachmentId/download'
        : '/api/message-attachments/$attachmentId/download';
    final response = await http.get(
      Uri.parse('$_base$path'),
      headers: await _authHeaders(),
    );
    if (response.statusCode < 200 || response.statusCode >= 300) {
      _parse(response, 'Download chat attachment');
    }
    return response.bodyBytes;
  }

  Future<Map<String, dynamic>> getStudentChatContacts(int hostelId) async {
    final response = await http.get(
      Uri.parse('$_base/api/student/hostels/$hostelId/chat-contacts'),
      headers: await _authHeaders(),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'GetStudentChatContacts') as Map,
    );
  }

  Future<Map<String, dynamic>> openStudentConversation({
    required int hostelId,
    required String recipientType,
    required int recipientUserId,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/student/conversations'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'hostel_id': hostelId,
        'recipient_type': recipientType,
        'recipient_user_id': recipientUserId,
      }),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'OpenStudentConversation') as Map,
    );
  }

  Future<List<dynamic>> getAnnouncements() async {
    final response = await http.get(
      Uri.parse('$_base/api/announcements'),
      headers: await _authHeaders(),
    );
    return _parse(response, 'GetAnnouncements') as List<dynamic>;
  }

  /// Student's own verified invoice and balance statement.  The server
  /// calculates payments from approved receipts and warden cash entries.
  Future<Map<String, dynamic>> getStudentFeeStatement({
    DateTime? from,
    DateTime? to,
  }) async {
    String dateOnly(DateTime value) =>
        '${value.year.toString().padLeft(4, '0')}-'
        '${value.month.toString().padLeft(2, '0')}-'
        '${value.day.toString().padLeft(2, '0')}';
    final response = await http.get(
      Uri.parse('$_base/api/fee-statements').replace(
        queryParameters: {
          if (from != null) 'from': dateOnly(from),
          if (to != null) 'to': dateOnly(to),
        },
      ),
      headers: await _authHeaders(),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'GetStudentFeeStatement') as Map,
    );
  }

  Future<Map<String, dynamic>> getInvoicePaymentDestination(
    int invoiceId,
  ) async {
    final response = await http.get(
      Uri.parse('$_base/api/fee-invoices/$invoiceId/payment-destination'),
      headers: await _authHeaders(),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'GetInvoicePaymentDestination') as Map,
    );
  }

  Future<Map<String, dynamic>> submitFeeReceipt({
    required int invoiceId,
    required String filename,
    required String contentType,
    required String contentBase64,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/fee-invoices/$invoiceId/evidence'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'filename': filename,
        'content_type': contentType,
        'content_base64': contentBase64,
      }),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'SubmitFeeReceipt') as Map,
    );
  }

  Future<Map<String, dynamic>> submitStudentPaymentProof({
    required int invoiceId,
    required double amount,
    required String paymentReference,
    required DateTime paidAt,
    required String filename,
    required String contentType,
    required String contentBase64,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/fee-invoices/$invoiceId/payment-proofs'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'amount': amount,
        'payment_reference': paymentReference.trim(),
        'paid_at': paidAt.toUtc().toIso8601String(),
        'filename': filename,
        'content_type': contentType,
        'content_base64': contentBase64,
      }),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'SubmitStudentPaymentProof') as Map,
    );
  }

  /// 10.17: student deletes their own account (password confirmed).
  Future<void> deleteStudentAccount(String password) async {
    final response = await http.post(
      Uri.parse('$_base/api/student/account/delete'),
      headers: await _authHeaders(),
      body: jsonEncode({'password': password}),
    );
    _parse(response, 'DeleteStudentAccount');
    await AuthStore.clear();
  }

  Future<void> logout() async {
    // Round 22: logging out ends live location sending on this phone.
    await LiveLocationSender.instance.stop();
    await AuthStore.clear();
  }

  // ===========================================================================
  // OWNER REGISTRATION / OTP
  // ===========================================================================

  Future<Map<String, dynamic>> sendOwnerOtp({
    required String name,
    required String email,
    required String password,
    required String cnic,
    required String city,
    required String phone,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/owner/send-otp'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'full_name': name.trim(),
        'email': email.trim().toLowerCase(),
        'password': password,
        'cnic': cnic.trim(),
        'city': city.trim(),
        'phone': phone.trim(),
      }),
    );

    return Map<String, dynamic>.from(_parse(response, 'SendOwnerOtp') as Map);
  }

  Future<Map<String, dynamic>> verifyOwnerOtp({
    required String email,
    required String otp,
    required String password,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/owner/verify-otp'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'email': email.trim().toLowerCase(),
        'otp': otp.trim(),
        'password': password,
      }),
    );

    return Map<String, dynamic>.from(_parse(response, 'VerifyOwnerOtp') as Map);
  }

  // ===========================================================================
  // STUDENT APIs
  // ===========================================================================

  Future<List<dynamic>> getHostels({
    String? city,
    double? minRent,
    double? maxRent,
    List<String>? amenities,
    double? lat,
    double? lng,
    double? radiusKm,
  }) async {
    final params = <String, String>{};

    if (city != null) {
      params['city'] = city;
    }

    if (minRent != null) {
      params['min_rent'] = minRent.toString();
    }

    if (maxRent != null) {
      params['max_rent'] = maxRent.toString();
    }

    if (amenities != null && amenities.isNotEmpty) {
      params['amenities'] = amenities.join(',');
    }

    if (lat != null) {
      params['lat'] = lat.toString();
    }

    if (lng != null) {
      params['lng'] = lng.toString();
    }

    if (radiusKm != null) {
      params['radius_km'] = radiusKm.toString();
    }

    final uri = Uri.parse(
      '$_base/api/student/hostels',
    ).replace(queryParameters: params);

    final response = await http.get(uri, headers: await _authHeaders());

    return _parse(response, 'GetHostels') as List<dynamic>;
  }

  Future<Map<String, dynamic>> getHostelDetail(int id) async {
    final response = await http.get(
      Uri.parse('$_base/api/hostels/$id'),
      headers: await _authHeaders(),
    );

    return Map<String, dynamic>.from(
      _parse(response, 'GetHostelDetail') as Map,
    );
  }

  Future<int> _currentUserId() async {
    final user = await AuthStore.getUser();
    final id = int.tryParse('${user?['id'] ?? ''}');
    if (id == null) throw Exception('Please sign in again.');
    return id;
  }

  // Backend: GET /api/favorites/:user_id
  Future<List<dynamic>> getFavourites() async {
    final uid = await _currentUserId();
    final response = await http.get(
      Uri.parse('$_base/api/favorites/$uid'),
      headers: await _authHeaders(),
    );

    return _parse(response, 'GetFavourites') as List<dynamic>;
  }

  // Backend: POST /api/favorites
  Future<Map<String, dynamic>> addFavourite(int hostelId) async {
    final response = await http.post(
      Uri.parse('$_base/api/favorites'),
      headers: await _authHeaders(),
      body: jsonEncode({'hostel_id': hostelId}),
    );

    return Map<String, dynamic>.from(_parse(response, 'AddFavourite') as Map);
  }

  // Backend: DELETE /api/favorites/:user_id/:hostel_id
  Future<void> removeFavourite(int hostelId) async {
    final uid = await _currentUserId();
    final response = await http.delete(
      Uri.parse('$_base/api/favorites/$uid/$hostelId'),
      headers: await _authHeaders(),
    );

    _parse(response, 'RemoveFavourite');
  }

  Future<List<dynamic>> getBookings() async {
    final response = await http.get(
      Uri.parse('$_base/api/bookings'),
      headers: await _authHeaders(),
    );

    return _parse(response, 'GetBookings') as List<dynamic>;
  }

  Future<Map<String, dynamic>> createBooking(
    int hostelId,
    String? checkIn,
    String? checkOut, {
    String? requestedRoomType,
    Map<String, dynamic>? application,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/bookings'),
      headers: {
        ...await _authHeaders(),
        'Idempotency-Key': 'booking-${DateTime.now().microsecondsSinceEpoch}',
      },
      body: jsonEncode({
        'hostel_id': hostelId,
        if (checkIn != null) 'check_in': checkIn,
        if (checkOut != null) 'check_out': checkOut,
        if (requestedRoomType != null && requestedRoomType.trim().isNotEmpty)
          'requested_room_type': requestedRoomType.trim().toLowerCase(),
        if (application != null) 'application': application,
      }),
    );

    return Map<String, dynamic>.from(_parse(response, 'CreateBooking') as Map);
  }

  Future<List<dynamic>> getStudentHostelRooms(int hostelId) async {
    final response = await http.get(
      Uri.parse('$_base/api/student/hostels/$hostelId/rooms'),
      headers: await _authHeaders(),
    );
    return _parse(response, 'GetStudentHostelRooms') as List<dynamic>;
  }

  Future<List<dynamic>> getStudentRoomMatches(int bookingId) async {
    final response = await http.get(
      Uri.parse('$_base/api/student/bookings/$bookingId/room-matches'),
      headers: await _authHeaders(),
    );
    final data = Map<String, dynamic>.from(
      _parse(response, 'GetStudentRoomMatches') as Map,
    );
    return List<dynamic>.from(data['matches'] as List? ?? const []);
  }

  Future<Map<String, dynamic>> activateHostelAccess({
    required int bookingId,
    required String password,
  }) async {
    final response = await http.post(
      Uri.parse(
        '$_base/api/student/bookings/$bookingId/hostel-access/activate',
      ),
      headers: await _authHeaders(),
      body: jsonEncode({'password': password}),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'ActivateHostelAccess') as Map,
    );
  }

  Future<Map<String, dynamic>> selectStudentBed({
    required int bookingId,
    required int roomId,
    required String bedNumber,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/student/bookings/$bookingId/select-bed'),
      headers: await _authHeaders(),
      body: jsonEncode({'room_id': roomId, 'bed_number': bedNumber}),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'SelectStudentBed') as Map,
    );
  }

  Future<Map<String, dynamic>> submitReview({
    required int hostelId,
    required double overallRating,
    double? cleanliness,
    double? facilities,
    double? management,
    String? textReview,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/reviews'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'hostel_id': hostelId,
        'overall_rating': overallRating.round(),
        'cleanliness': (cleanliness ?? overallRating).round(),
        'facilities': (facilities ?? overallRating).round(),
        'management': (management ?? overallRating).round(),
        if (textReview != null) 'text_review': textReview,
      }),
    );

    return Map<String, dynamic>.from(_parse(response, 'SubmitReview') as Map);
  }

  Future<Map<String, dynamic>> fileComplaint({
    required int hostelId,
    required String category,
    required String severity,
    required String description,
    List<String> attachments = const [],
    bool isAnonymous = false,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/complaints'),
      headers: {
        ...await _authHeaders(),
        'Idempotency-Key': 'complaint-${DateTime.now().microsecondsSinceEpoch}',
      },
      body: jsonEncode({
        'hostel_id': hostelId,
        'category': category,
        'severity': severity,
        'description': description,
        'attachments': attachments,
        'is_anonymous': isAnonymous,
      }),
    );

    return Map<String, dynamic>.from(_parse(response, 'FileComplaint') as Map);
  }

  Future<List<dynamic>> getComplaints() async {
    final response = await http.get(
      Uri.parse('$_base/api/complaints'),
      headers: {
        ...await _authHeaders(),
        'Cache-Control': 'no-cache',
      },
    );

    return _parse(response, 'GetComplaints') as List<dynamic>;
  }

  Future<Map<String, dynamic>> getRecommendations({int topK = 5}) async {
    final uri = Uri.parse(
      '$_base/api/student/recommendations',
    ).replace(queryParameters: {'top_k': topK.toString()});

    final response = await http.get(uri, headers: await _authHeaders());

    return Map<String, dynamic>.from(
      _parse(response, 'GetRecommendations') as Map,
    );
  }

  // ===========================================================================
  // OWNER APIs
  // ===========================================================================

  Future<Map<String, dynamic>> registerHostel({
    required String name,
    required String hostelType,
    required String city,
    required String address,
    String? area,
    double? latitude,
    double? longitude,
    int? totalCapacity,
    int? floors,
    int? totalRooms,
    double? monthlyRent,
    List<String>? amenities,
    String? description,
    List<Map<String, dynamic>>? roomTypes,
    List<Map<String, double>>? attendanceBoundary,
    List<Map<String, dynamic>>? rooms,
    List<String>? facilities,
    List<String>? rules,
    Map<String, dynamic>? messInfo,
    List<Map<String, dynamic>>? media,
    String? contactPhone,
    String? contactEmail,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/owner/hostels'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'name': name,
        'hostel_type': hostelType,
        'city': city,
        'address': address,
        if (area != null) 'area': area.trim(),
        if (latitude != null) 'latitude': latitude,
        if (longitude != null) 'longitude': longitude,
        if (totalCapacity != null) 'total_capacity': totalCapacity,
        if (floors != null) 'floors': floors,
        if (totalRooms != null) 'total_rooms': totalRooms,
        if (monthlyRent != null) 'monthly_rent': monthlyRent,
        if (amenities != null) 'amenities': amenities,
        if (description != null) 'description': description,
        if (roomTypes != null) 'room_types': roomTypes,
        if (attendanceBoundary != null)
          'attendance_boundary': attendanceBoundary,
        if (rooms != null) 'rooms': rooms,
        if (facilities != null) 'facilities': facilities,
        if (rules != null) 'rules': rules,
        if (messInfo != null) 'mess_info': messInfo,
        if (media != null) 'media': media,
        if (contactPhone != null) 'contact_phone': contactPhone.trim(),
        if (contactEmail != null) 'contact_email': contactEmail.trim(),
      }),
    );

    return Map<String, dynamic>.from(_parse(response, 'RegisterHostel') as Map);
  }

  Future<List<dynamic>> getOwnerHostels() async {
    final response = await http
        .get(
          Uri.parse('$_base/api/owner/hostels'),
          headers: await _authHeaders(),
        )
        .timeout(const Duration(seconds: 10));

    return _parse(response, 'GetOwnerHostels') as List<dynamic>;
  }

  Future<Map<String, dynamic>> updateOwnerHostelAttendanceBoundary({
    required int hostelId,
    required List<Map<String, double>> boundary,
  }) async {
    final response = await http.put(
      Uri.parse('$_base/api/owner/hostels/$hostelId/attendance-geofence'),
      headers: await _authHeaders(),
      body: jsonEncode({'boundary': boundary}),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'UpdateOwnerHostelAttendanceBoundary') as Map,
    );
  }

  Future<Map<String, dynamic>> getOwnerDashboard() async {
    final response = await http.get(
      Uri.parse('$_base/api/owner/dashboard'),
      headers: await _authHeaders(),
    );

    return Map<String, dynamic>.from(
      _parse(response, 'GetOwnerDashboard') as Map,
    );
  }

  Future<Map<String, dynamic>> getOwnerReports({String? range}) async {
    final response = await http.get(
      Uri.parse('$_base/api/owner/reports').replace(
        queryParameters: range == null ? null : {'range': range},
      ),
      headers: await _authHeaders(),
    );

    return Map<String, dynamic>.from(
      _parse(response, 'GetOwnerReports') as Map,
    );
  }

  Future<List<dynamic>> getOwnerFeeRecords(String billingMonth) async {
    final uri = Uri.parse(
      '$_base/api/owner/fee-records',
    ).replace(queryParameters: {'billing_month': billingMonth});
    final response = await http.get(uri, headers: await _authHeaders());
    final data = Map<String, dynamic>.from(
      _parse(response, 'GetOwnerFeeRecords') as Map,
    );
    return List<dynamic>.from(data['records'] as List? ?? const []);
  }

  Future<void> setupOwnerRentRecord({
    required int bookingId,
    required String billingMonth,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/owner/fee-records/$bookingId/setup'),
      headers: await _authHeaders(),
      body: jsonEncode({'billing_month': billingMonth}),
    );
    _parse(response, 'SetupOwnerRentRecord');
  }

  Future<void> recordOwnerCashFeePayment({
    required int invoiceId,
    required double amount,
    required String receivedOn,
    String paymentMethod = 'Cash',
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/owner/cash-fee-payments'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'invoice_id': invoiceId,
        'amount': amount,
        'received_on': receivedOn,
        'payment_method': paymentMethod,
      }),
    );
    _parse(response, 'RecordOwnerCashFeePayment');
  }

  Future<Map<String, dynamic>> reviewOwnerFeeReceipt({
    required int receiptId,
    required String status,
    String reviewNote = '',
    String? paymentMethod,
    DateTime? paidAt,
  }) async {
    final response = await http.patch(
      Uri.parse('$_base/api/owner/fee-receipts/$receiptId'),
      headers: await _authHeaders(),
      body: jsonEncode({'status': status, 'review_note': reviewNote, if (paymentMethod != null) 'payment_method': paymentMethod, if (paidAt != null) 'paid_at': paidAt.toUtc().toIso8601String()}),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'ReviewOwnerFeeReceipt') as Map,
    );
  }

  Future<List<dynamic>> getHostelRooms(int hostelId) async {
    final response = await http
        .get(
          Uri.parse('$_base/api/hostels/$hostelId/rooms'),
          headers: await _authHeaders(),
        )
        .timeout(const Duration(seconds: 10));

    return _parse(response, 'GetHostelRooms') as List<dynamic>;
  }

  Future<void> saveOwnerRoomPlan(
    int hostelId,
    List<Map<String, dynamic>> rooms,
    int floors,
  ) async {
    final response = await http
        .put(
          Uri.parse('$_base/api/owner/hostels/$hostelId/room-plan'),
          headers: await _authHeaders(),
          body: jsonEncode({'floors': floors, 'rooms': rooms}),
        )
        .timeout(const Duration(seconds: 30));
    _parse(response, 'Save room plan');
  }

  Future<Map<String, dynamic>> addRoom({
    required int hostelId,
    required String roomNumber,
    required String floorLabel,
    required int capacity,
    required String roomType,
    required int monthlyRent,
    required List<String> bedNumbers,
    required List<String> amenities,
    String? notes,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/rooms'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'hostel_id': hostelId,
        'room_number': roomNumber.trim(),
        'floor_label': floorLabel.trim(),
        'capacity': capacity,
        'room_type': roomType.trim(),
        'monthly_rent': monthlyRent,
        'bed_numbers': bedNumbers,
        'amenities': amenities,
        if (notes != null && notes.trim().isNotEmpty) 'notes': notes.trim(),
      }),
    );

    return Map<String, dynamic>.from(_parse(response, 'AddRoom'));
  }

  Future<Map<String, dynamic>> updateRoom({
    required int roomId,
    required String roomNumber,
    String? floorLabel,
    required int capacity,
    required int availableCapacity,
    required String roomType,
    required int monthlyRent,
    List<String>? amenities,
    String? notes,
  }) async {
    final response = await http.patch(
      Uri.parse('$_base/api/rooms/$roomId'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'room_number': roomNumber.trim(),
        if (floorLabel != null) 'floor_label': floorLabel.trim(),
        'capacity': capacity,
        'available_capacity': availableCapacity,
        'room_type': roomType.trim(),
        'monthly_rent': monthlyRent,
        if (amenities != null) 'amenities': amenities,
        if (notes != null) 'notes': notes.trim(),
      }),
    );

    return Map<String, dynamic>.from(_parse(response, 'UpdateRoom') as Map);
  }

  Future<Map<String, dynamic>> updateOwnerHostel({
    required int hostelId,
    required Map<String, dynamic> updates,
  }) async {
    final response = await http
        .patch(
          Uri.parse('$_base/api/owner/hostels/$hostelId'),
          headers: await _authHeaders(),
          body: jsonEncode(updates),
        )
        .timeout(const Duration(seconds: 30));

    return Map<String, dynamic>.from(
      _parse(response, 'UpdateOwnerHostel') as Map,
    );
  }

  Future<List<dynamic>> getOwnerWardens() async {
    final response = await http.get(
      Uri.parse('$_base/api/owner/wardens'),
      headers: await _authHeaders(),
    );

    return _parse(response, 'GetOwnerWardens') as List<dynamic>;
  }

  Future<Map<String, dynamic>> updateWardenAccountStatus({
    required int wardenId,
    required bool enabled,
  }) async {
    final response = await http.patch(
      Uri.parse('$_base/api/owner/wardens/$wardenId/account-status'),
      headers: await _authHeaders(),
      body: jsonEncode({'status': enabled ? 'active' : 'disabled'}),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'UpdateWardenAccountStatus') as Map,
    );
  }

  Future<Map<String, dynamic>> resetOwnerWardenPassword(int wardenId) async {
    final response = await http.post(
      Uri.parse('$_base/api/owner/wardens/$wardenId/reset-password'),
      headers: await _authHeaders(),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'ResetOwnerWardenPassword') as Map,
    );
  }

  Future<Map<String, dynamic>> resetOwnerManagedAccountPassword(int userId) async {
    final response = await http.post(
      Uri.parse('$_base/api/owner/credentials/$userId/reset-password'),
      headers: await _authHeaders(),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'ResetOwnerManagedAccountPassword') as Map,
    );
  }

  Future<Map<String, dynamic>> addWarden({
    required int hostelId,
    required String name,
    required String email,
    required String phone,
    required String cnic,
    required String city,
    required String shift,
    required List<String> floors,
    required Map<String, bool> permissions,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/owner/wardens'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'hostel_id': hostelId,
        'name': name.trim(),
        'email': email.trim().toLowerCase(),
        'phone': phone.trim(),
        'cnic': cnic.trim(),
        'city': city.trim(),
        'shift': shift,
        'floors': floors,
        'permissions': permissions,
      }),
    );

    return Map<String, dynamic>.from(_parse(response, 'AddWarden') as Map);
  }

  Future<List<dynamic>> getOwnerStudents() async {
    final response = await http.get(
      Uri.parse('$_base/api/owner/students'),
      headers: await _authHeaders(),
    );

    final data = _parse(response, 'GetOwnerStudents');

    if (data is Map && data['students'] is List) {
      return List<dynamic>.from(data['students']);
    }

    return [];
  }

  Future<Map<String, dynamic>> addOwnerStudent({
    required String name,
    String? email,
    required String phone,
    String? cnic,
    String? city,
    String? university,
    String? department,
    String? semester,
    String? parentName,
    String? parentPhone,
    String? parentEmail,
    String? parentRelation,
    String? parentCity,
    String? admissionDate,
    String? plannedJoiningDate,
    int? hostelId,
    List<Map<String, dynamic>>? guardians,
    Map<String, dynamic>? roommatePreferences,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/owner/students'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'name': name.trim(),
        if (email != null && email.trim().isNotEmpty)
          'email': email.trim().toLowerCase(),
        'phone': phone.trim(),
        if (cnic != null) 'cnic': cnic.trim(),
        if (city != null) 'city': city.trim(),
        if (university != null) 'university': university.trim(),
        if (department != null) 'department': department.trim(),
        if (semester != null) 'semester': semester.trim(),
        if (parentName != null) 'parent_name': parentName.trim(),
        if (parentPhone != null) 'parent_phone': parentPhone.trim(),
        if (parentEmail != null) 'parent_email': parentEmail.trim(),
        if (parentRelation != null) 'parent_relation': parentRelation.trim(),
        if (parentCity != null) 'parent_city': parentCity.trim(),
        if (admissionDate != null && admissionDate.trim().isNotEmpty) 'admission_date': admissionDate.trim(),
        if (plannedJoiningDate != null && plannedJoiningDate.trim().isNotEmpty) 'planned_joining_date': plannedJoiningDate.trim(),
        if (hostelId != null) 'hostel_id': hostelId,
        if (roommatePreferences != null) 'roommate_preferences': roommatePreferences,
        if (guardians != null) 'guardians': guardians,
      }),
    );

    return Map<String, dynamic>.from(
      _parse(response, 'AddOwnerStudent') as Map,
    );
  }

  Future<Map<String, dynamic>> updateOwnerStudent({
    required int studentId,
    required Map<String, dynamic> updates,
  }) async {
    final response = await http.patch(
      Uri.parse('$_base/api/owner/students/$studentId'),
      headers: await _authHeaders(),
      body: jsonEncode(updates),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'UpdateOwnerStudent') as Map,
    );
  }

  Future<List<dynamic>> getOwnerRoommateMatches(int studentId) async {
    final response = await http.get(
      Uri.parse('$_base/api/owner/students/$studentId/roommate-matches'),
      headers: await _authHeaders(),
    );
    final data = _parse(response, 'GetOwnerRoommateMatches');
    return data is Map && data['matches'] is List
        ? List<dynamic>.from(data['matches'])
        : <dynamic>[];
  }

  Future<List<dynamic>> getOwnerBookings() async {
    final response = await http.get(
      Uri.parse('$_base/api/owner/bookings'),
      headers: await _authHeaders(),
    );

    return _parse(response, 'GetOwnerBookings') as List<dynamic>;
  }

  Future<Map<String, dynamic>> updateOwnerBooking(
    int bookingId,
    String status,
  ) async {
    final response = await http.patch(
      Uri.parse('$_base/api/owner/bookings/$bookingId'),
      headers: await _authHeaders(),
      body: jsonEncode({'status': status}),
    );

    return Map<String, dynamic>.from(
      _parse(response, 'UpdateOwnerBooking') as Map,
    );
  }

  Future<Map<String, dynamic>> issueOwnerHostelCredential(int bookingId) async {
    final response = await http.post(
      Uri.parse(
        '$_base/api/owner/bookings/$bookingId/hostel-access-credentials',
      ),
      headers: await _authHeaders(),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'IssueOwnerHostelCredential') as Map,
    );
  }

  Future<Map<String, dynamic>> issueOwnerParentCredential(
    int bookingId, {
    required String parentName,
    required String parentEmail,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/owner/bookings/$bookingId/parent-credentials'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'parent_name': parentName.trim(),
        'parent_email': parentEmail.trim().toLowerCase(),
      }),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'IssueOwnerParentCredential') as Map,
    );
  }

  Future<List<dynamic>> getOwnerParentCredentials() async {
    final response = await http.get(
      Uri.parse('$_base/api/owner/parent-credentials'),
      headers: await _authHeaders(),
    );
    final data = Map<String, dynamic>.from(
      _parse(response, 'GetOwnerParentCredentials') as Map,
    );
    return List<dynamic>.from(data['parents'] as List? ?? const []);
  }

  Future<List<dynamic>> getOwnerComplaints() async {
    final response = await http.get(
      Uri.parse('$_base/api/owner/complaints'),
      headers: await _authHeaders(),
    );

    return _parse(response, 'GetOwnerComplaints') as List<dynamic>;
  }

  // ══════════════════════════════════════════════════════════════════
  // WARDEN APIs
  // ══════════════════════════════════════════════════════════════════

  // ------------------------------------------------------------------
  // DASHBOARD
  // ------------------------------------------------------------------

  Future<Map<String, dynamic>> getWardenDashboard() async {
    final r = await http.get(
      Uri.parse('$_base/api/warden/dashboard'),
      headers: await _authHeaders(),
    );

    return _parse(r, 'GetWardenDashboard') as Map<String, dynamic>;
  }

  // ------------------------------------------------------------------
  // FEES + RENT
  // ------------------------------------------------------------------

  Future<List<dynamic>> getWardenFeeRecords(String billingMonth) async {
    final uri = Uri.parse(
      '$_base/api/warden/fee-records',
    ).replace(queryParameters: {'billing_month': billingMonth});
    final response = await http.get(uri, headers: await _authHeaders());
    final data = Map<String, dynamic>.from(
      _parse(response, 'GetWardenFeeRecords') as Map,
    );
    return List<dynamic>.from(data['records'] as List? ?? const []);
  }

  Future<Map<String, dynamic>> setupWardenRentRecord({
    required int bookingId,
    required String billingMonth,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/warden/fee-records/$bookingId/setup'),
      headers: await _authHeaders(),
      body: jsonEncode({'billing_month': billingMonth}),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'SetupWardenRentRecord') as Map,
    );
  }

  Future<Map<String, dynamic>> getWardenStudentRentRecords(
    int studentId,
  ) async {
    final response = await http.get(
      Uri.parse('$_base/api/warden/students/$studentId/rent-records'),
      headers: await _authHeaders(),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'GetWardenStudentRentRecords') as Map,
    );
  }

  Future<Map<String, dynamic>> recordWardenCashFeePayment({
    required int invoiceId,
    required double amount,
    required String receivedOn,
    String? note,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/warden/cash-fee-payments'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'invoice_id': invoiceId,
        'amount': amount,
        'received_on': receivedOn,
        if (note != null && note.trim().isNotEmpty) 'note': note.trim(),
      }),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'RecordWardenCashFeePayment') as Map,
    );
  }

  Future<Map<String, dynamic>> updateWardenCashFeePayment({
    required int paymentId,
    required double amount,
    required String receivedOn,
    String? note,
  }) async {
    final response = await http.patch(
      Uri.parse('$_base/api/warden/cash-fee-payments/$paymentId'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'amount': amount,
        'received_on': receivedOn,
        if (note != null && note.trim().isNotEmpty) 'note': note.trim(),
      }),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'UpdateWardenCashFeePayment') as Map,
    );
  }

  Future<http_raw.Response> downloadFeeReceipt(int receiptId) async {
    final response = await http.get(
      Uri.parse('$_base/api/fee-receipts/$receiptId/download'),
      headers: await _authHeaders(),
    );
    if (response.statusCode < 200 || response.statusCode >= 300) {
      throw Exception('Unable to download the uploaded receipt.');
    }
    return response;
  }

  Future<Map<String, dynamic>> reviewWardenFeeReceipt({
    required int receiptId,
    required String status,
    required String note,
    String? paymentMethod,
    DateTime? paidAt,
  }) async {
    final response = await http.patch(
      Uri.parse('$_base/api/warden/fee-receipts/$receiptId'),
      headers: await _authHeaders(),
      body: jsonEncode({'status': status, 'review_note': note.trim(), if (paymentMethod != null) 'payment_method': paymentMethod, if (paidAt != null) 'paid_at': paidAt.toUtc().toIso8601String()}),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'ReviewWardenFeeReceipt') as Map,
    );
  }

  // ------------------------------------------------------------------
  // COMPLAINTS
  // ------------------------------------------------------------------

  Future<List<dynamic>> getWardenComplaints() async {
    final r = await http.get(
      Uri.parse('$_base/api/warden/complaints'),
      headers: await _authHeaders(),
    );

    return _parse(r, 'GetWardenComplaints') as List<dynamic>;
  }

  Future<Map<String, dynamic>> analyzeWardenComplaint({
    required String description,
  }) async {
    final r = await http.post(
      Uri.parse('$_base/api/warden/complaint-analysis'),
      headers: await _authHeaders(),
      body: jsonEncode({'description': description.trim()}),
    );
    return Map<String, dynamic>.from(
      _parse(r, 'AnalyzeWardenComplaint') as Map,
    );
  }

  Future<Map<String, dynamic>> createWardenComplaint({
    required int studentId,
    required String category,
    required String severity,
    required String description,
  }) async {
    final r = await http.post(
      Uri.parse('$_base/api/warden/complaints'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'student_id': studentId,
        'category': category,
        'severity': severity.toLowerCase(),
        'description': description,
      }),
    );
    return Map<String, dynamic>.from(_parse(r, 'CreateWardenComplaint') as Map);
  }

  Future<Map<String, dynamic>> updateWardenComplaint({
    required int complaintId,
    required String status,
    String? note,
    String? safeResolutionSummary,
    String? actionsTaken,
    String? preventionFollowUpNotes,
  }) async {
    final r = await http.patch(
      Uri.parse('$_base/api/warden/complaints/$complaintId'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'status': status,
        if (note != null && note.trim().isNotEmpty) 'note': note.trim(),
        if (safeResolutionSummary != null &&
            safeResolutionSummary.trim().isNotEmpty)
          'safe_resolution_summary': safeResolutionSummary.trim(),
        if (actionsTaken != null && actionsTaken.trim().isNotEmpty)
          'actions_taken': actionsTaken.trim(),
        if (preventionFollowUpNotes != null &&
            preventionFollowUpNotes.trim().isNotEmpty)
          'prevention_follow_up_notes': preventionFollowUpNotes.trim(),
      }),
    );

    return _parse(r, 'UpdateWardenComplaint') as Map<String, dynamic>;
  }

  // ------------------------------------------------------------------
  // ATTENDANCE
  // ------------------------------------------------------------------

  Future<List<dynamic>> getWardenAttendance({String? date}) async {
    final uri = Uri.parse(
      '$_base/api/warden/attendance',
    ).replace(queryParameters: {if (date != null) 'date': date});

    final r = await http.get(uri, headers: await _authHeaders());

    return _parse(r, 'GetWardenAttendance') as List<dynamic>;
  }

  Future<Map<String, dynamic>> saveWardenAttendance({
    required int studentId,
    required String status,
    String? date,
  }) async {
    final r = await http.post(
      Uri.parse('$_base/api/warden/attendance'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'student_id': studentId,
        'status': status,
        if (date != null) 'date': date,
      }),
    );

    return _parse(r, 'SaveWardenAttendance') as Map<String, dynamic>;
  }

  Future<List<dynamic>> getDailyWardenAttendance(String date) async {
    final uri = Uri.parse(
      '$_base/api/warden/daily-attendance',
    ).replace(queryParameters: {'date': date});
    final r = await http.get(uri, headers: await _authHeaders());
    return List<dynamic>.from(_parse(r, 'GetDailyWardenAttendance') as List);
  }

  Future<Map<String, dynamic>> saveDailyWardenAttendance({
    required String date,
    required List<Map<String, dynamic>> records,
  }) async {
    final r = await http.post(
      Uri.parse('$_base/api/warden/daily-attendance'),
      headers: await _authHeaders(),
      body: jsonEncode({'date': date, 'records': records}),
    );
    return Map<String, dynamic>.from(
      _parse(r, 'SaveDailyWardenAttendance') as Map,
    );
  }

  // ------------------------------------------------------------------
  // QR GATE ATTENDANCE
  // ------------------------------------------------------------------

  Future<Map<String, dynamic>> getWardenAssignedHostel() async {
    final r = await http.get(
      Uri.parse('$_base/api/warden/assigned-hostel'),
      headers: await _authHeaders(),
    );
    return Map<String, dynamic>.from(
      _parse(r, 'GetWardenAssignedHostel') as Map,
    );
  }

  Future<Map<String, dynamic>> createGateQr({
    required int hostelId,
    String gateLabel = 'Main Gate',
  }) async {
    final r = await http.post(
      Uri.parse('$_base/api/warden/hostels/$hostelId/gate-qr'),
      headers: await _authHeaders(),
      body: jsonEncode({'gate_label': gateLabel.trim()}),
    );
    return Map<String, dynamic>.from(_parse(r, 'CreateGateQr') as Map);
  }

  Future<List<dynamic>> getGateQrs(int hostelId) async {
    final r = await http.get(
      Uri.parse('$_base/api/warden/hostels/$hostelId/gate-qr'),
      headers: await _authHeaders(),
    );
    final data = Map<String, dynamic>.from(_parse(r, 'GetGateQrs') as Map);
    return List<dynamic>.from(data['gates'] ?? const []);
  }

  Future<Map<String, dynamic>> getQrAttendanceDashboard(
    int hostelId, {
    String? date,
  }) async {
    final uri = Uri.parse('$_base/api/warden/attendance/dashboard').replace(
      queryParameters: {
        'hostel_id': '$hostelId',
        if (date != null) 'date': date,
      },
    );
    final r = await http.get(uri, headers: await _authHeaders());
    return Map<String, dynamic>.from(
      _parse(r, 'GetQrAttendanceDashboard') as Map,
    );
  }

  /// Round 21: refused gate scans for the warden's Suspicious scans list.
  Future<List<dynamic>> getSuspiciousScans(int hostelId, {String? date}) async {
    final uri = Uri.parse('$_base/api/warden/attendance/suspicious-scans').replace(
      queryParameters: {
        'hostel_id': '$hostelId',
        if (date != null) 'date': date,
      },
    );
    final r = await http.get(uri, headers: await _authHeaders());
    final data = Map<String, dynamic>.from(_parse(r, 'GetSuspiciousScans') as Map);
    return List<dynamic>.from(data['scans'] ?? const []);
  }

  /// Manual and QR gate scans are stored together as attendance events.
  /// A warden uses this only when a student could not complete a QR scan.
  Future<Map<String, dynamic>> recordManualGateAttendance({
    required int hostelId,
    required int studentId,
    required String direction,
    required DateTime occurredAt,
  }) async {
    final idempotencyKey =
        'warden-${hostelId}-${studentId}-${direction}-${DateTime.now().microsecondsSinceEpoch}';
    final r = await http.post(
      Uri.parse('$_base/api/warden/attendance/events'),
      headers: {...await _authHeaders(), 'Idempotency-Key': idempotencyKey},
      body: jsonEncode({
        'hostel_id': hostelId,
        'student_id': studentId,
        'direction': direction,
        'occurred_at': occurredAt.toUtc().toIso8601String(),
        'entry_point': 'Warden manual correction',
      }),
    );
    return Map<String, dynamic>.from(
      _parse(r, 'RecordManualGateAttendance') as Map,
    );
  }

  Future<List<dynamic>> getStudentGateAttendance() async {
    final r = await http.get(
      Uri.parse('$_base/api/student/attendance/gate-requests'),
      headers: await _authHeaders(),
    );
    final data = Map<String, dynamic>.from(
      _parse(r, 'GetStudentGateAttendance') as Map,
    );
    return List<dynamic>.from(data['requests'] ?? const []);
  }

  /// Authoritative attendance events, including QR scans and any corrections.
  Future<List<dynamic>> getStudentAttendanceEvents({
    int? hostelId,
    DateTime? from,
    DateTime? to,
  }) async {
    final uri = Uri.parse('$_base/api/student/attendance').replace(
      queryParameters: {
        if (hostelId != null && hostelId > 0) 'hostel_id': '$hostelId',
        if (from != null) 'from': from.toUtc().toIso8601String(),
        if (to != null) 'to': to.toUtc().toIso8601String(),
      },
    );
    final response = await http.get(uri, headers: await _authHeaders());
    final data = Map<String, dynamic>.from(
      _parse(response, 'GetStudentAttendanceEvents') as Map,
    );
    return List<dynamic>.from(data['events'] as List? ?? const []);
  }

  Future<Map<String, dynamic>> getStudentQrAttendanceAccess() async {
    final r = await http.get(
      Uri.parse('$_base/api/student/attendance/qr-access'),
      headers: await _authHeaders(),
    );
    return Map<String, dynamic>.from(
      _parse(r, 'GetStudentQrAttendanceAccess') as Map,
    );
  }

  Future<Map<String, dynamic>> submitGateAttendance({
    required String gateCode,
    required String direction,
    double? latitude,
    double? longitude,
    double? accuracyMeters,
  }) async {
    final r = await http.post(
      Uri.parse('$_base/api/student/attendance/gate-requests'),
      headers: {
        ...await _authHeaders(),
        'Idempotency-Key':
            'mobile-${DateTime.now().microsecondsSinceEpoch}-${direction.toLowerCase()}',
      },
      body: jsonEncode({
        'gate_code': gateCode,
        'direction': direction.toLowerCase(),
        if (latitude != null && longitude != null && accuracyMeters != null)
          'location': {
            'latitude': latitude,
            'longitude': longitude,
            'accuracy_m': accuracyMeters,
          },
        if (latitude != null && longitude != null && accuracyMeters != null)
          'location_consent': true,
      }),
    );
    return Map<String, dynamic>.from(_parse(r, 'SubmitGateAttendance') as Map);
  }

  // ------------------------------------------------------------------
  // CONSENTED STUDENT LOCATION SHARING
  // ------------------------------------------------------------------

  Future<List<dynamic>> getStudentLocationSharingSessions() async {
    final response = await http.get(
      Uri.parse('$_base/api/student/location-sharing/sessions'),
      headers: await _authHeaders(),
    );
    final data = Map<String, dynamic>.from(
      _parse(response, 'GetStudentLocationSharingSessions') as Map,
    );
    return List<dynamic>.from(data['sessions'] as List? ?? const []);
  }

  Future<Map<String, dynamic>> startStudentLocationSharing({
    required int durationMinutes,
    bool historyEnabled = false,
    bool geofencingEnabled = false,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/student/location-sharing/sessions'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'duration_minutes': durationMinutes,
        'history_enabled': historyEnabled,
        'geofencing_enabled': geofencingEnabled,
      }),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'StartStudentLocationSharing') as Map,
    );
  }

  Future<void> sendStudentLocationUpdate({
    required int sessionId,
    required double latitude,
    required double longitude,
    double? accuracyMeters,
  }) async {
    final response = await http.post(
      Uri.parse(
        '$_base/api/student/location-sharing/sessions/$sessionId/updates',
      ),
      headers: {
        ...await _authHeaders(),
        'Idempotency-Key': 'location-${DateTime.now().microsecondsSinceEpoch}',
      },
      body: jsonEncode({
        'latitude': latitude,
        'longitude': longitude,
        if (accuracyMeters != null) 'accuracy_m': accuracyMeters,
      }),
    );
    _parse(response, 'SendStudentLocationUpdate');
  }

  Future<void> revokeStudentLocationSharing(int sessionId) async {
    final response = await http.post(
      Uri.parse(
        '$_base/api/student/location-sharing/sessions/$sessionId/revoke',
      ),
      headers: await _authHeaders(),
    );
    _parse(response, 'RevokeStudentLocationSharing');
  }

  Future<List<dynamic>> getParentChildren() async {
    final response = await http.get(
      Uri.parse('$_base/api/parent/children'),
      headers: await _authHeaders(),
    );
    final data = Map<String, dynamic>.from(
      _parse(response, 'GetParentChildren') as Map,
    );
    final children = List<dynamic>.from(data['children'] as List? ?? const []);
    // P-1: the child chosen in the dashboard switcher is returned first, so
    // every parent screen (which uses the first child) follows the selection.
    final prefs = await SharedPreferences.getInstance();
    final selected = prefs.getString(parentSelectedChildKey);
    if (selected != null) {
      final index = children.indexWhere((c) => c is Map && c['id']?.toString() == selected);
      if (index > 0) children.insert(0, children.removeAt(index));
    }
    return children;
  }

  Future<Map<String, dynamic>> getParentProfile() async {
    final response = await http.get(Uri.parse('$_base/api/parent/profile'), headers: await _authHeaders());
    final data = Map<String, dynamic>.from(_parse(response, 'GetParentProfile') as Map);
    return Map<String, dynamic>.from(data['profile'] as Map);
  }

  Future<Map<String, dynamic>> updateParentProfile({
    required String name,
    required String phone,
    required String relation,
    required String cnic,
    String personalEmail = '',
  }) async {
    final response = await http.put(
      Uri.parse('$_base/api/parent/profile'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'name': name.trim(),
        'personal_email': personalEmail.trim(),
        'phone': phone.trim(),
        'relation': relation.trim(),
        'cnic': cnic.trim(),
      }),
    );
    final data = Map<String, dynamic>.from(_parse(response, 'UpdateParentProfile') as Map);
    return Map<String, dynamic>.from(data['profile'] as Map);
  }

  Future<Map<String, dynamic>> runParentVoiceCommand({
    required String transcript,
    String language = 'en',
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/parent/voice/command'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'transcript': transcript.trim(),
        'language': language,
      }),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'ParentVoiceCommand') as Map,
    );
  }

  Future<List<dynamic>> getNotifications() async {
    final response = await http.get(
      Uri.parse('$_base/api/notifications'),
      headers: await _authHeaders(),
    );
    final data = _parse(response, 'GetNotifications');
    return List<dynamic>.from(data as List? ?? const []);
  }

  Future<void> registerNotificationDevice(String token, String platform) async {
    final response = await http.post(
      Uri.parse('$_base/api/notifications/devices'),
      headers: await _authHeaders(),
      body: jsonEncode({'token': token, 'platform': platform}),
    );
    _parse(response, 'RegisterNotificationDevice');
  }

  Future<void> unregisterNotificationDevice(String token) async {
    final response = await http.delete(
      Uri.parse('$_base/api/notifications/devices'),
      headers: await _authHeaders(),
      body: jsonEncode({'token': token}),
    );
    if (response.statusCode != 204) _parse(response, 'UnregisterNotificationDevice');
  }

  Future<void> markNotificationRead(int notificationId) async {
    final response = await http.patch(
      Uri.parse('$_base/api/notifications/$notificationId/read'),
      headers: await _authHeaders(),
    );
    _parse(response, 'MarkNotificationRead');
  }

  Future<Map<String, dynamic>> createStudentEmergency({
    String alertType = 'general',
    String? description,
    double? latitude,
    double? longitude,
    double? accuracyMeters,
  }) async {
    final key = 'student-emergency-${DateTime.now().microsecondsSinceEpoch}';
    final response = await http.post(
      Uri.parse('$_base/api/emergencies'),
      headers: {...await _authHeaders(), 'Idempotency-Key': key},
      body: jsonEncode({
        'alert_type': alertType,
        if (description != null && description.trim().isNotEmpty)
          'description': description.trim(),
        if (latitude != null && longitude != null) 'latitude': latitude,
        if (latitude != null && longitude != null) 'longitude': longitude,
        if (accuracyMeters != null) 'location_accuracy_m': accuracyMeters,
      }),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'CreateStudentEmergency') as Map,
    );
  }

  Future<Map<String, dynamic>> getParentChildOverview(int studentId) async {
    final response = await http.get(
      Uri.parse('$_base/api/parent/children/$studentId/overview'),
      headers: await _authHeaders(),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'GetParentChildOverview') as Map,
    );
  }

  Future<Map<String, dynamic>> getParentChildLocation(int studentId) async {
    final response = await http.get(
      Uri.parse('$_base/api/parent/children/$studentId/location'),
      headers: await _authHeaders(),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'GetParentChildLocation') as Map,
    );
  }

  Future<List<dynamic>> getParentChildAttendance(
    int studentId, {
    DateTime? from,
    DateTime? to,
  }) async {
    final uri = Uri.parse('$_base/api/parent/children/$studentId/attendance').replace(
      queryParameters: {
        if (from != null) 'from': from.toUtc().toIso8601String(),
        if (to != null) 'to': to.toUtc().toIso8601String(),
      },
    );
    final response = await http.get(
      uri,
      headers: await _authHeaders(),
    );
    final data = Map<String, dynamic>.from(
      _parse(response, 'GetParentChildAttendance') as Map,
    );
    return List<dynamic>.from(data['events'] as List? ?? const []);
  }

  Future<List<dynamic>> getParentChildFeeInvoices(int studentId) async {
    final response = await http.get(
      Uri.parse('$_base/api/parent/children/$studentId/fee-invoices'),
      headers: await _authHeaders(),
    );
    final data = Map<String, dynamic>.from(
      _parse(response, 'GetParentChildFeeInvoices') as Map,
    );
    return List<dynamic>.from(data['invoices'] as List? ?? const []);
  }

  Future<List<dynamic>> getParentChildAnnouncements(int studentId) async {
    final response = await http.get(
      Uri.parse('$_base/api/parent/children/$studentId/announcements'),
      headers: await _authHeaders(),
    );
    final data = Map<String, dynamic>.from(
      _parse(response, 'GetParentChildAnnouncements') as Map,
    );
    return List<dynamic>.from(data['announcements'] as List? ?? const []);
  }

  Future<List<dynamic>> getParentChildEmergencies(int studentId) async {
    final response = await http.get(
      Uri.parse('$_base/api/parent/children/$studentId/emergencies'),
      headers: await _authHeaders(),
    );
    final data = Map<String, dynamic>.from(
      _parse(response, 'GetParentChildEmergencies') as Map,
    );
    return List<dynamic>.from(data['incidents'] as List? ?? const []);
  }

  Future<List<dynamic>> getConversations() async {
    final response = await http.get(
      Uri.parse('$_base/api/conversations'),
      headers: await _authHeaders(),
    );
    final data = Map<String, dynamic>.from(
      _parse(response, 'GetConversations') as Map,
    );
    return List<dynamic>.from(data['conversations'] as List? ?? const []);
  }

  Future<Map<String, dynamic>> openParentConversation({
    required int studentId,
    required String type,
    int? staffUserId,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/parent/conversations'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'student_id': studentId,
        'type': type,
        if (staffUserId != null) 'staff_user_id': staffUserId,
      }),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'OpenParentConversation') as Map,
    );
  }

  Future<List<dynamic>> getConversationMessages(int conversationId) async {
    final response = await http.get(
      Uri.parse('$_base/api/conversations/$conversationId/messages'),
      headers: await _authHeaders(),
    );
    final data = Map<String, dynamic>.from(
      _parse(response, 'GetConversationMessages') as Map,
    );
    return List<dynamic>.from(data['messages'] as List? ?? const []);
  }

  Future<Map<String, dynamic>> sendConversationMessage({
    required int conversationId,
    required String body,
    String? audioData,
    String? audioMime,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/conversations/$conversationId/messages'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'body': body.trim(),
        if (audioData != null) 'audio_data': audioData,
        if (audioMime != null) 'audio_mime': audioMime,
      }),
    );
    return Map<String, dynamic>.from(
      _parse(response, 'SendConversationMessage') as Map,
    );
  }

  Future<void> deleteConversationMessage(int messageId, {required String scope}) async {
    final response = await http.delete(
      Uri.parse('$_base/api/conversation-messages/$messageId?scope=$scope'),
      headers: await _authHeaders(),
    );
    _parse(response, 'DeleteConversationMessage');
  }

  Future<void> markConversationMessageRead(int messageId) async {
    final response = await http.post(
      Uri.parse('$_base/api/conversation-messages/$messageId/read'),
      headers: await _authHeaders(),
    );
    _parse(response, 'MarkConversationMessageRead');
  }

  // ------------------------------------------------------------------
  // ANNOUNCEMENTS
  // ------------------------------------------------------------------

  Future<List<dynamic>> getWardenAnnouncements() async {
    final r = await http.get(
      Uri.parse('$_base/api/announcements'),
      headers: await _authHeaders(),
    );

    return _parse(r, 'GetWardenAnnouncements') as List<dynamic>;
  }

  Future<Map<String, dynamic>> postAnnouncement({
    required int hostelId,
    required String title,
    required String body,
    String audience = 'residents',
  }) async {
    final r = await http.post(
      Uri.parse('$_base/api/announcements'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'hostel_id': hostelId,
        'title': title.trim(),
        'body': body.trim(),
        'audience': audience,
      }),
    );

    return _parse(r, 'PostAnnouncement') as Map<String, dynamic>;
  }

  // ------------------------------------------------------------------
  // PENALTIES
  // ------------------------------------------------------------------

  Future<List<dynamic>> getWardenPenalties() async {
    final r = await http.get(
      Uri.parse('$_base/api/warden/penalties'),
      headers: await _authHeaders(),
    );

    return _parse(r, 'GetWardenPenalties') as List<dynamic>;
  }

  Future<List<dynamic>> getStudentPenalties() async {
    final response = await http.get(
      Uri.parse('$_base/api/student/penalties'),
      headers: await _authHeaders(),
    );
    final data = Map<String, dynamic>.from(
      _parse(response, 'GetStudentPenalties') as Map,
    );
    return List<dynamic>.from(data['penalties'] as List? ?? const []);
  }

  Future<Map<String, dynamic>> assignPenalty({
    required int studentId,
    required String reason,
    required double amount,
    required DateTime penaltyDate,
    String? note,
  }) async {
    final r = await http.post(
      Uri.parse('$_base/api/warden/penalties'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'student_id': studentId,
        'reason': reason.trim(),
        'amount': amount,
        'penalty_date': '${penaltyDate.year.toString().padLeft(4, '0')}-${penaltyDate.month.toString().padLeft(2, '0')}-${penaltyDate.day.toString().padLeft(2, '0')}',
        if (note != null && note.trim().isNotEmpty) 'note': note.trim(),
      }),
    );

    return _parse(r, 'AssignPenalty') as Map<String, dynamic>;
  }

  Future<Map<String, dynamic>> markWardenPenaltyPaid(int penaltyId, {String? paymentMethod, DateTime? paidAt}) async {
    final r = await http.patch(
      Uri.parse('$_base/api/warden/penalties/$penaltyId/paid'),
      headers: await _authHeaders(),
      body: jsonEncode({if (paymentMethod != null) 'payment_method': paymentMethod, if (paidAt != null) 'paid_at': paidAt.toUtc().toIso8601String()}),
    );
    return Map<String, dynamic>.from(_parse(r, 'MarkWardenPenaltyPaid') as Map);
  }

  Future<Map<String, dynamic>> submitStudentPenaltyPayment({
    required int penaltyId,
    required String method,
    int? paymentDestinationId,
    String? paymentReference,
    DateTime? paidAt,
    String? filename,
    String? contentType,
    String? contentBase64,
  }) async {
    final response = await http.post(
      Uri.parse('$_base/api/student/penalties/$penaltyId/payment'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'method': method,
        if (paymentDestinationId != null) 'payment_destination_id': paymentDestinationId,
        if (paymentReference != null) 'payment_reference': paymentReference.trim(),
        if (paidAt != null) 'paid_at': paidAt.toUtc().toIso8601String(),
        if (filename != null) 'filename': filename,
        if (contentType != null) 'content_type': contentType,
        if (contentBase64 != null) 'content_base64': contentBase64,
      }),
    );
    return Map<String, dynamic>.from(_parse(response, 'SubmitStudentPenaltyPayment') as Map);
  }

  Future<http_raw.Response> downloadWardenPenaltyReceipt(int penaltyId) async {
    final response = await http.get(
      Uri.parse('$_base/api/warden/penalties/$penaltyId/receipt'),
      headers: await _authHeaders(),
    );
    if (response.statusCode < 200 || response.statusCode >= 300) {
      throw Exception('Unable to download the penalty receipt.');
    }
    return response;
  }

  // ------------------------------------------------------------------
  // ROOM ALLOCATION
  // ------------------------------------------------------------------

  Future<List<dynamic>> getWardenRooms() async {
    final r = await http.get(
      Uri.parse('$_base/api/warden/rooms'),
      headers: await _authHeaders(),
    );

    return _parse(r, 'GetWardenRooms') as List<dynamic>;
  }

  Future<List<dynamic>> getWardenRoomAllocations() async {
    final r = await http.get(
      Uri.parse('$_base/api/warden/room-allocations'),
      headers: await _authHeaders(),
    );
    return List<dynamic>.from(_parse(r, 'GetWardenRoomAllocations') as List);
  }

  Future<List<dynamic>> getWardenRoomChangeRequests() async {
    final r = await http.get(
      Uri.parse('$_base/api/warden/room-change-requests'),
      headers: await _authHeaders(),
    );
    final data = Map<String, dynamic>.from(
      _parse(r, 'GetWardenRoomChangeRequests') as Map,
    );
    return List<dynamic>.from(data['requests'] as List? ?? const []);
  }

  Future<Map<String, dynamic>> decideWardenRoomChangeRequest({
    required int requestId,
    required String status,
  }) async {
    final r = await http.patch(
      Uri.parse('$_base/api/warden/room-change-requests/$requestId'),
      headers: await _authHeaders(),
      body: jsonEncode({'status': status}),
    );
    return Map<String, dynamic>.from(
      _parse(r, 'DecideWardenRoomChangeRequest') as Map,
    );
  }

  Future<Map<String, dynamic>> allocateRoom({
    required int studentId,
    required int roomId,
    int? bedId,
  }) async {
    final r = await http.post(
      Uri.parse('$_base/api/warden/room-allocation'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'student_id': studentId,
        'room_id': roomId,
        if (bedId != null) 'bed_id': bedId,
      }),
    );

    return _parse(r, 'AllocateRoom') as Map<String, dynamic>;
  }

  Future<Map<String, dynamic>> changeBookingAllocation({
    required int bookingId,
    required int roomId,
    required String bedNumber,
  }) async {
    final r = await http.post(
      Uri.parse('$_base/api/bookings/$bookingId/assign-room'),
      headers: await _authHeaders(),
      body: jsonEncode({'room_id': roomId, 'bed_number': bedNumber}),
    );
    return Map<String, dynamic>.from(
      _parse(r, 'ChangeBookingAllocation') as Map,
    );
  }

  Future<Map<String, dynamic>> deallocateBookingRoom(int bookingId) async {
    final r = await http.delete(
      Uri.parse('$_base/api/bookings/$bookingId/room-allocation'),
      headers: await _authHeaders(),
    );
    return Map<String, dynamic>.from(_parse(r, 'DeallocateBookingRoom') as Map);
  }

  Future<List<dynamic>> getAvailableRoomsForBooking(int bookingId) async {
    final r = await http.get(
      Uri.parse('$_base/api/bookings/$bookingId/available-rooms'),
      headers: await _authHeaders(),
    );
    return List<dynamic>.from(_parse(r, 'GetAvailableRoomsForBooking') as List);
  }

  // ------------------------------------------------------------------
  // STUDENTS + PARENTS
  // ------------------------------------------------------------------

  Future<List<dynamic>> getWardenStudents() async {
    final r = await http.get(
      Uri.parse('$_base/api/warden/students'),
      headers: await _authHeaders(),
    );

    return _parse(r, 'GetWardenStudents') as List<dynamic>;
  }

  Future<List<dynamic>> getWardenUnallocatedStudents() async {
    final r = await http.get(
      Uri.parse('$_base/api/warden/unallocated-students'),
      headers: await _authHeaders(),
    );
    return _parse(r, 'GetWardenUnallocatedStudents') as List<dynamic>;
  }

  Future<Map<String, dynamic>> getWardenStudentDetails(int studentId) async {
    final r = await http.get(
      Uri.parse('$_base/api/warden/students/$studentId'),
      headers: await _authHeaders(),
    );

    return _parse(r, 'GetWardenStudentDetails') as Map<String, dynamic>;
  }

  Future<Map<String, dynamic>> createWardenStudent(
    Map<String, dynamic> student,
  ) async {
    final r = await http.post(
      Uri.parse('$_base/api/warden/students'),
      headers: await _authHeaders(),
      body: jsonEncode(student),
    );
    return Map<String, dynamic>.from(_parse(r, 'CreateWardenStudent') as Map);
  }

  Future<void> updateWardenStudent(
    int studentId,
    Map<String, dynamic> student,
  ) async {
    final r = await http.put(
      Uri.parse('$_base/api/warden/students/$studentId'),
      headers: await _authHeaders(),
      body: jsonEncode(student),
    );
    _parse(r, 'UpdateWardenStudent');
  }

  // ------------------------------------------------------------------
  // EMPTY BEDS
  // ------------------------------------------------------------------

  Future<List<dynamic>> getWardenEmptyBeds() async {
    final r = await http.get(
      Uri.parse('$_base/api/warden/empty-beds'),
      headers: await _authHeaders(),
    );

    return _parse(r, 'GetWardenEmptyBeds') as List<dynamic>;
  }

  Future<Map<String, dynamic>> notifyEmptyBed({
    required int roomId,
    int? bedId,
  }) async {
    final r = await http.post(
      Uri.parse('$_base/api/warden/empty-beds/notify'),
      headers: await _authHeaders(),
      body: jsonEncode({'room_id': roomId, if (bedId != null) 'bed_id': bedId}),
    );

    return _parse(r, 'NotifyEmptyBed') as Map<String, dynamic>;
  }

  // ------------------------------------------------------------------
  // CHAT
  // ------------------------------------------------------------------

  Future<List<dynamic>> getWardenConversations() async {
    final r = await http.get(
      Uri.parse('$_base/api/warden/conversations'),
      headers: await _authHeaders(),
    );

    return _parse(r, 'GetWardenConversations') as List<dynamic>;
  }

  Future<List<dynamic>> getWardenChatContacts() async {
    final r = await http.get(
      Uri.parse('$_base/api/warden/chat-contacts'),
      headers: await _authHeaders(),
    );
    return _parse(r, 'GetWardenChatContacts') as List<dynamic>;
  }

  Future<Map<String, dynamic>> openWardenConversation({
    required int studentId,
    required String recipientType,
    int? parentUserId,
  }) async {
    final r = await http.post(
      Uri.parse('$_base/api/warden/conversations'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'student_id': studentId,
        'recipient_type': recipientType,
        if (parentUserId != null) 'parent_user_id': parentUserId,
      }),
    );

    return Map<String, dynamic>.from(
      _parse(r, 'OpenWardenConversation') as Map,
    );
  }

  Future<List<dynamic>> getWardenMessages(int conversationId) async {
    final r = await http.get(
      Uri.parse(
        '$_base/api/warden/conversations/'
        '$conversationId/messages',
      ),
      headers: await _authHeaders(),
    );

    return _parse(r, 'GetWardenMessages') as List<dynamic>;
  }

  Future<Map<String, dynamic>> sendWardenMessage({
    required int conversationId,
    required String message,
    String? audioData,
    String? audioMime,
  }) async {
    final r = await http.post(
      Uri.parse(
        '$_base/api/warden/conversations/'
        '$conversationId/messages',
      ),
      headers: await _authHeaders(),
      body: jsonEncode({
        'message': message.trim(),
        if (audioData != null) 'audio_data': audioData,
        if (audioMime != null) 'audio_mime': audioMime,
      }),
    );

    return _parse(r, 'SendWardenMessage') as Map<String, dynamic>;
  }

  // ------------------------------------------------------------------
  // CLEANING SCHEDULE
  // ------------------------------------------------------------------

  Future<List<dynamic>> getCleaningSchedule() async {
    final r = await http.get(
      Uri.parse('$_base/api/warden/cleaning-schedule'),
      headers: await _authHeaders(),
    );

    return _parse(r, 'GetCleaningSchedule') as List<dynamic>;
  }

  Future<List<dynamic>> getWardenCleaningAreas() async {
    final r = await http.get(Uri.parse('$_base/api/warden/cleaning-areas'), headers: await _authHeaders());
    final data = Map<String, dynamic>.from(_parse(r, 'GetWardenCleaningAreas') as Map);
    return List<dynamic>.from(data['areas'] as List? ?? const []);
  }

  Future<Map<String, dynamic>> createCleaningSchedule({
    required String area,
    required String floorLabel,
    required String locationType,
    required String shift,
  }) async {
    final r = await http.post(
      Uri.parse('$_base/api/warden/cleaning-schedule'),
      headers: await _authHeaders(),
      body: jsonEncode({
        'area': area.trim(),
        'floor_label': floorLabel.trim(),
        'location_type': locationType,
        'shift': shift,
      }),
    );

    return _parse(r, 'CreateCleaningSchedule') as Map<String, dynamic>;
  }

  Future<Map<String, dynamic>> updateCleaningSchedule({
    required int scheduleId,
    required String status,
  }) async {
    final r = await http.patch(
      Uri.parse(
        '$_base/api/warden/cleaning-schedule/'
        '$scheduleId',
      ),
      headers: await _authHeaders(),
      body: jsonEncode({'status': status}),
    );

    return _parse(r, 'UpdateCleaningSchedule') as Map<String, dynamic>;
  }

  Future<Map<String, dynamic>> getWardenMealTimetable() async {
    final r = await http.get(Uri.parse('$_base/api/warden/meal-timetable'), headers: await _authHeaders());
    return Map<String, dynamic>.from(_parse(r, 'GetWardenMealTimetable') as Map);
  }

  Future<Map<String, dynamic>> saveWardenMealMenu({required int dayOfWeek, required String mealKey, required String menuText}) async {
    final r = await http.put(Uri.parse('$_base/api/warden/meal-timetable'), headers: await _authHeaders(), body: jsonEncode({'day_of_week': dayOfWeek, 'meal_key': mealKey, 'menu_text': menuText.trim()}));
    return Map<String, dynamic>.from(_parse(r, 'SaveWardenMealMenu') as Map);
  }
}
