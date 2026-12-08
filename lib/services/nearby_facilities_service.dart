import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'package:latlong2/latlong.dart';

/// A facility near a hostel (hospital, pharmacy, food, transport...).
class NearbyFacility {
  final String name;
  final String category;
  final LatLng point;
  const NearbyFacility({required this.name, required this.category, required this.point});

  IconData get icon => facilityIcon(category);
  Color get color => facilityColor(category);
}

IconData facilityIcon(String category) {
  switch (category) {
    case 'hospital':
      return Icons.local_hospital_rounded;
    case 'pharmacy':
      return Icons.medication_rounded;
    case 'food':
      return Icons.restaurant_rounded;
    case 'grocery':
      return Icons.local_grocery_store_rounded;
    case 'transport':
      return Icons.directions_bus_rounded;
    case 'bank':
      return Icons.local_atm_rounded;
    case 'education':
      return Icons.school_rounded;
    default:
      return Icons.place_rounded;
  }
}

Color facilityColor(String category) {
  switch (category) {
    case 'hospital':
    case 'pharmacy':
      return const Color(0xFFD32F2F);
    case 'food':
      return const Color(0xFFEF6C00);
    case 'grocery':
      return const Color(0xFF6A1B9A);
    case 'transport':
      return const Color(0xFF1565C0);
    case 'bank':
      return const Color(0xFF2E7D32);
    default:
      return const Color(0xFF0A6B6E);
  }
}

/// Queries OpenStreetMap's Overpass API for facilities around a point
/// (logic reused from the former HostelDiscoveryScreen Overpass search).
class NearbyFacilitiesService {
  // The main Overpass server is often busy or blocks browser requests, so
  // try public mirrors in turn before giving up.
  static const _endpoints = [
    'https://overpass-api.de/api/interpreter',
    'https://overpass.kumi.systems/api/interpreter',
    'https://overpass.private.coffee/api/interpreter',
  ];

  static String _categoryFor(Map tags) {
    final amenity = tags['amenity']?.toString();
    final shop = tags['shop']?.toString();
    if (amenity == 'hospital' || amenity == 'clinic' || amenity == 'doctors') return 'hospital';
    if (amenity == 'pharmacy') return 'pharmacy';
    if (amenity == 'restaurant' || amenity == 'cafe' || amenity == 'fast_food') return 'food';
    if (shop == 'supermarket' || shop == 'convenience') return 'grocery';
    if (amenity == 'bank' || amenity == 'atm') return 'bank';
    if (amenity == 'university' || amenity == 'college' || amenity == 'library') return 'education';
    if (tags['highway'] == 'bus_stop' || tags['public_transport'] != null || amenity == 'bus_station') return 'transport';
    return 'other';
  }

  static Future<List<NearbyFacility>> fetch(LatLng center, {int radiusMeters = 1500}) async {
    final around = '(around:$radiusMeters,${center.latitude},${center.longitude})';
    final query = '''
[out:json][timeout:20];
(
  node["amenity"~"hospital|clinic|pharmacy|restaurant|cafe|fast_food|bank|atm|university|college|library|bus_station"]$around;
  node["shop"~"supermarket|convenience"]$around;
  node["highway"="bus_stop"]$around;
  way["amenity"~"hospital|university|college"]$around;
);
out center 120;
''';
    // Servers at capacity answer 502, and some mirrors answer 200 with an
    // HTML error page, so only accept a real JSON result. Two rounds.
    Map<String, dynamic>? json;
    for (var round = 0; round < 2 && json == null; round++) {
      for (final endpoint in _endpoints) {
        try {
          final r = await http
              .post(Uri.parse(endpoint), headers: {'Content-Type': 'application/x-www-form-urlencoded'}, body: {'data': query})
              .timeout(const Duration(seconds: 15));
          if (r.statusCode != 200) continue;
          final decoded = jsonDecode(r.body);
          if (decoded is Map<String, dynamic> && decoded['elements'] is List) {
            json = decoded;
            break;
          }
        } catch (_) {
          // Network / CORS / non-JSON reply on this server: try the next one.
        }
      }
    }
    if (json == null) throw Exception('Nearby places are unavailable right now. Please try again later.');
    final elements = (json['elements'] as List?) ?? const [];
    final out = <NearbyFacility>[];
    for (final el in elements) {
      if (el is! Map) continue;
      double? lat;
      double? lon;
      if (el['type'] == 'node') {
        lat = (el['lat'] as num?)?.toDouble();
        lon = (el['lon'] as num?)?.toDouble();
      } else {
        final c = el['center'];
        lat = (c?['lat'] as num?)?.toDouble();
        lon = (c?['lon'] as num?)?.toDouble();
      }
      if (lat == null || lon == null) continue;
      final tags = (el['tags'] as Map?) ?? const {};
      final category = _categoryFor(tags);
      final name = (tags['name'] ?? (category == 'transport' ? 'Bus stop' : category)).toString();
      out.add(NearbyFacility(name: name, category: category, point: LatLng(lat, lon)));
    }
    return out;
  }
}
