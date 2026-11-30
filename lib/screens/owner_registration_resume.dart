import 'package:flutter/material.dart';
import '../models/owner_registration_draft.dart';
import '../models/owner_room_setup_draft.dart';
import 'owner_hostel_info_screen.dart';
import 'owner_hostel_map_screen.dart';
import 'owner_floor_room_setup_screen.dart';
import 'owner_step_facilities.dart';
import 'owner_steps_mess_safety_rules.dart';
import 'owner_step_images.dart';

void resumeOwnerRegistration(BuildContext context, String email) {
  final draft = OwnerRegistrationDraft.read(email);
  OwnerRoomSetupDraft.replace(
    (draft['roomPlan'] as List? ?? [])
        .map((r) => Map<String, dynamic>.from(r))
        .toList(),
  );
  OwnerRegistrationDraft.restoreAttendanceBoundary(email);
  final current = draft['current'];
  if (current == null || current == 'OwnerHostelInfoScreen') return;
  final steps = [
    "OwnerHostelInfoScreen",
    "OwnerHostelMapScreen",
    "OwnerFloorRoomSetupScreen",
    "OwnerStepFacilities",
    "OwnerStepMess",
    "OwnerStepSafety",
    "OwnerStepRules",
    "OwnerStepImages",
    "OwnerStepReview",
  ];
  final last = steps.indexOf(current.toString());
  for (var i = 1; i <= last; i++) {
    final record = draft[steps[i]];
    if (record is! Map || record['args'] is! Map) break;
    final args = Map<String, dynamic>.from(record['args']);
    final page = ownerDraftPage(steps[i], args);
    Navigator.of(context).push(MaterialPageRoute(builder: (_) => page));
  }
}

Widget ownerDraftPage(String step, Map<String, dynamic> a) {
  switch (step) {
    case 'OwnerHostelInfoScreen':
      return OwnerHostelInfoScreen(
        ownerEmail: a['ownerEmail'] as String,
        ownerName: a['ownerName'] as String,
      );
    case 'OwnerHostelMapScreen':
      return OwnerHostelMapScreen(
        ownerEmail: a['ownerEmail'] as String,
        ownerName: a['ownerName'] as String,
        hostelName: a['hostelName'] as String,
        hostelType: a['hostelType'] as String,
        city: a['city'] as String,
        address: a['address'] as String,
        area: registrationDraftArea(a),
      );
    case 'OwnerFloorRoomSetupScreen':
      return OwnerFloorRoomSetupScreen(
        ownerEmail: a['ownerEmail'] as String,
        ownerName: a['ownerName'] as String,
        hostelName: a['hostelName'] as String,
        hostelType: a['hostelType'] as String,
        city: a['city'] as String,
        address: a['address'] as String,
        area: registrationDraftArea(a),
        latitude: (a['latitude'] as num).toDouble(),
        longitude: (a['longitude'] as num).toDouble(),
      );
    case 'OwnerStepFacilities':
      return OwnerStepFacilities(
        ownerEmail: a['ownerEmail'] as String,
        ownerName: a['ownerName'] as String,
        hostelName: a['hostelName'] as String,
        hostelType: a['hostelType'] as String,
        city: a['city'] as String,
        address: a['address'] as String,
        area: registrationDraftArea(a),
        latitude: (a['latitude'] as num).toDouble(),
        longitude: (a['longitude'] as num).toDouble(),
        totalFloors: a['totalFloors'] as int,
        totalRooms: a['totalRooms'] as int,
        totalCapacity: a['totalCapacity'] as int,
        roomTypes: (a['roomTypes'] as List)
            .map((e) => Map<String, dynamic>.from(e))
            .toList(),
      );
    case 'OwnerStepMess':
      return OwnerStepMess(
        ownerEmail: a['ownerEmail'] as String,
        ownerName: a['ownerName'] as String,
        hostelName: a['hostelName'] as String,
        hostelType: a['hostelType'] as String,
        city: a['city'] as String,
        address: a['address'] as String,
        area: registrationDraftArea(a),
        latitude: (a['latitude'] as num).toDouble(),
        longitude: (a['longitude'] as num).toDouble(),
        totalFloors: a['totalFloors'] as int,
        totalRooms: a['totalRooms'] as int,
        totalCapacity: a['totalCapacity'] as int,
        roomTypes: (a['roomTypes'] as List)
            .map((e) => Map<String, dynamic>.from(e))
            .toList(),
        facilities: List<String>.from(a['facilities']),
      );
    case 'OwnerStepSafety':
      return OwnerStepSafety(
        ownerEmail: a['ownerEmail'] as String,
        ownerName: a['ownerName'] as String,
        hostelName: a['hostelName'] as String,
        hostelType: a['hostelType'] as String,
        city: a['city'] as String,
        address: a['address'] as String,
        area: registrationDraftArea(a),
        latitude: (a['latitude'] as num).toDouble(),
        longitude: (a['longitude'] as num).toDouble(),
        totalFloors: a['totalFloors'] as int,
        totalRooms: a['totalRooms'] as int,
        totalCapacity: a['totalCapacity'] as int,
        roomTypes: (a['roomTypes'] as List)
            .map((e) => Map<String, dynamic>.from(e))
            .toList(),
        facilities: List<String>.from(a['facilities']),
        messIncluded: a['messIncluded'] as bool,
        extraMessCharges: a['extraMessCharges'] as bool,
        messCharges: a['messCharges'] as String,
        mealsPerDay: a['mealsPerDay'] as int,
        mealType: a['mealType'] as String,
        mealTimings: List<String>.from(a['mealTimings']),
        menuItems: List<String>.from(a['menuItems']),
      );
    case 'OwnerStepRules':
      return OwnerStepRules(
        ownerEmail: a['ownerEmail'] as String,
        ownerName: a['ownerName'] as String,
        hostelName: a['hostelName'] as String,
        hostelType: a['hostelType'] as String,
        city: a['city'] as String,
        address: a['address'] as String,
        area: registrationDraftArea(a),
        latitude: (a['latitude'] as num).toDouble(),
        longitude: (a['longitude'] as num).toDouble(),
        totalFloors: a['totalFloors'] as int,
        totalRooms: a['totalRooms'] as int,
        totalCapacity: a['totalCapacity'] as int,
        roomTypes: (a['roomTypes'] as List)
            .map((e) => Map<String, dynamic>.from(e))
            .toList(),
        facilities: List<String>.from(a['facilities']),
        messIncluded: a['messIncluded'] as bool,
        extraMessCharges: a['extraMessCharges'] as bool,
        messCharges: a['messCharges'] as String,
        mealsPerDay: a['mealsPerDay'] as int,
        mealType: a['mealType'] as String,
        mealTimings: List<String>.from(a['mealTimings']),
        menuItems: List<String>.from(a['menuItems']),
        attendanceSystem: a['attendanceSystem'] as bool,
        attendanceType:
            a['attendanceType'] as String? ??
            _legacyAttendanceMethod(a['ownerEmail'] as String),
        entryCardSystem: a['entryCardSystem'] as bool,
        cctvInstalled: a['cctvInstalled'] as bool,
        cctvAreas: List<String>.from(a['cctvAreas']),
        wardenOnsite: a['wardenOnsite'] as bool,
        guardShifts: List<String>.from(a['guardShifts']),
        hasCurfew: a['hasCurfew'] as bool,
        curfewTime: a['curfewTime'] as String,
      );
    case 'OwnerStepImages':
      return OwnerStepImages(
        ownerEmail: a['ownerEmail'] as String,
        ownerName: a['ownerName'] as String,
        hostelName: a['hostelName'] as String,
        hostelType: a['hostelType'] as String,
        city: a['city'] as String,
        address: a['address'] as String,
        area: registrationDraftArea(a),
        latitude: (a['latitude'] as num).toDouble(),
        longitude: (a['longitude'] as num).toDouble(),
        totalFloors: a['totalFloors'] as int,
        totalRooms: a['totalRooms'] as int,
        totalCapacity: a['totalCapacity'] as int,
        roomTypes: (a['roomTypes'] as List)
            .map((e) => Map<String, dynamic>.from(e))
            .toList(),
        facilities: List<String>.from(a['facilities']),
        messIncluded: a['messIncluded'] as bool,
        extraMessCharges: a['extraMessCharges'] as bool,
        messCharges: a['messCharges'] as String,
        mealsPerDay: a['mealsPerDay'] as int,
        mealType: a['mealType'] as String,
        mealTimings: List<String>.from(a['mealTimings']),
        menuItems: List<String>.from(a['menuItems']),
        attendanceSystem: a['attendanceSystem'] as bool,
        entryCardSystem: a['entryCardSystem'] as bool,
        cctvInstalled: a['cctvInstalled'] as bool,
        cctvAreas: List<String>.from(a['cctvAreas']),
        wardenOnsite: a['wardenOnsite'] as bool,
        guardShifts: List<String>.from(a['guardShifts']),
        hasCurfew: a['hasCurfew'] as bool,
        curfewTime: a['curfewTime'] as String,
        attendanceType: a['attendanceType'] as String,
        lateEntryAllowed: a['lateEntryAllowed'] as bool,
        parentAbsenceNotification: a['parentAbsenceNotification'] as bool,
        guestPolicy: a['guestPolicy'] as String,
        paymentMethods: List<String>.from(a['paymentMethods']),
        finePolicy: a['finePolicy'] as bool,
        fineDetails: a['fineDetails'] as String,
        additionalRules: List<String>.from(a['additionalRules']),
      );
    case 'OwnerStepReview':
      return OwnerStepReview(
        ownerEmail: a['ownerEmail'] as String,
        ownerName: a['ownerName'] as String,
        hostelName: a['hostelName'] as String,
        hostelType: a['hostelType'] as String,
        city: a['city'] as String,
        address: a['address'] as String,
        area: registrationDraftArea(a),
        latitude: (a['latitude'] as num).toDouble(),
        longitude: (a['longitude'] as num).toDouble(),
        totalFloors: a['totalFloors'] as int,
        totalRooms: a['totalRooms'] as int,
        totalCapacity: a['totalCapacity'] as int,
        roomTypes: (a['roomTypes'] as List)
            .map((e) => Map<String, dynamic>.from(e))
            .toList(),
        facilities: List<String>.from(a['facilities']),
        messIncluded: a['messIncluded'] as bool,
        extraMessCharges: a['extraMessCharges'] as bool,
        messCharges: a['messCharges'] as String,
        mealsPerDay: a['mealsPerDay'] as int,
        mealType: a['mealType'] as String,
        mealTimings: List<String>.from(a['mealTimings']),
        menuItems: List<String>.from(a['menuItems']),
        attendanceSystem: a['attendanceSystem'] as bool,
        entryCardSystem: a['entryCardSystem'] as bool,
        cctvInstalled: a['cctvInstalled'] as bool,
        cctvAreas: List<String>.from(a['cctvAreas']),
        wardenOnsite: a['wardenOnsite'] as bool,
        guardShifts: List<String>.from(a['guardShifts']),
        hasCurfew: a['hasCurfew'] as bool,
        curfewTime: a['curfewTime'] as String,
        attendanceType: a['attendanceType'] as String,
        lateEntryAllowed: a['lateEntryAllowed'] as bool,
        parentAbsenceNotification: a['parentAbsenceNotification'] as bool,
        guestPolicy: a['guestPolicy'] as String,
        paymentMethods: List<String>.from(a['paymentMethods']),
        finePolicy: a['finePolicy'] as bool,
        fineDetails: a['fineDetails'] as String,
        additionalRules: List<String>.from(a['additionalRules']),
      );
    default:
      throw StateError('Unknown registration step');
  }
}

String _legacyAttendanceMethod(String email) {
  final draft = OwnerRegistrationDraft.read(email);
  final safety = draft['OwnerStepSafety']?['fields']?['attendanceType'];
  if (safety is String) return safety;
  final types = draft['OwnerStepRules']?['fields']?['_attendanceTypes'];
  if (types is Map) {
    for (final entry in types.entries) {
      if (entry.value == true) return entry.key.toString();
    }
  }
  return 'QR-Based (StayBuddy)';
}

String registrationDraftArea(Map<String, dynamic> args) {
  final draft = OwnerRegistrationDraft.read(
    args['ownerEmail']?.toString() ?? '',
  );
  final values = [
    args['area'],
    draft['OwnerHostelMapScreen']?['args']?['area'],
    draft['OwnerHostelInfoScreen']?['fields']?['_selectedArea'],
  ];
  for (final value in values) {
    if (value is String && value.trim().isNotEmpty) return value.trim();
  }
  return '';
}
